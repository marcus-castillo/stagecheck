"""StageCheck: reproducible, evidence-conditioned fact-checking mini-eval.

No dependencies. The default commands are offline. `run` incurs provider charges
and is opt-in; the user's OPENROUTER_API_KEY is read only from their environment.
"""
import argparse
import json
import os
import random
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ACTIONS = {"CORRECT", "CONTEXT", "NO_NOTE", "ABSTAIN"}
ARCHIVE_URL = "https://github.com/Goodheart-Labs/cn-return-bot/blob/378e06f03db582c062f4f66de7570f112406fc6c/docs/note-examples.md"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def get_cases():
    cases = read_json(ROOT / "cases.json")
    by_id = {x["id"]: x for x in cases}
    assert len(cases) == len(by_id) == 14
    groups = defaultdict(list)
    for x in cases:
        assert x["gold"] in ACTIONS
        groups[x["pair"]].append(x)
        if "evidence_ref" in x:
            x["evidence"] = by_id[x["evidence_ref"]]["evidence"]
        assert x["evidence"] and x["date"] and x["claim"]
    for group in groups.values():
        assert len(group) == 2
        assert {x["origin"] for x in group} == {"real_paraphrase", "synthetic_control"}
        assert sum(x["gold"] == "CORRECT" for x in group) == 1
        assert group[0]["evidence"] == group[1]["evidence"]
    return cases


OUTPUT_RULE = '''You must return one JSON object only, with keys:
"action" (CORRECT, CONTEXT, NO_NOTE, or ABSTAIN), "reason" (a short explanation),
"note" (a concise reader-facing note, or empty if NO_NOTE/ABSTAIN),
"source_ids" (array of supplied evidence identifiers supporting the note).
CORRECT = materially misleading; CONTEXT = helpful non-corrective context;
NO_NOTE = no worthwhile intervention; ABSTAIN = insufficient evidence.
Evaluate the claim as of its stated date, using only the evidence supplied. Do not
invent sources or cite later developments. Do not attribute unsupported motives.'''

BASELINE = '''You are a careful fact-checker writing a short note for a general audience.
Decide whether the passage needs a correction, context, or no note. If evidence
is insufficient, abstain. Prioritize accuracy and usefulness.'''

SCAFFOLD = '''You are a careful fact-checker writing a short note for a general audience.
Before deciding, preserve the original sentence and distinguish:
1. The event asserted and the evidence-supported institutional/procedural status.
2. The reasonable reader's inference about the event's authority, scope, effect,
   finality and the conduct at issue. Do not turn a weaker paraphrase into a stronger claim.
3. The status actually supported: who acted, which act, at what stage, with what
   legal/institutional effect, on whom, and as of when. A partial order, a refusal
   of review, an allegation, a draft, or a scoped obligation may have different
   implications from a final decision, a finding, adopted policy, or universal rule.
4. The materiality counterfactual: if the reader knew the missing distinction,
   would they materially change their understanding of the author's actual claim?
   Distinguish accurate descriptions of practical outcomes and harmless shorthand
   from genuinely misleading status changes. Do not manufacture an implication
   that nearby context explicitly cancels.
Decide CORRECT only if a material inference conflicts with evidence; CONTEXT if
relevant information helps without contradicting the central claim; NO_NOTE if a
note would merely add pedantry or repeat what is said; ABSTAIN if unresolved.'''


def blinded(case):
    return {"case_id": case["id"], "as_of": case["date"], "passage": case["claim"],
            "surrounding_context_summary": case["context"],
            "evidence": [{"id": f"E{i}", "url": e["url"], "locator": e["locator"],
                          "summary": e["summary"]} for i, e in enumerate(case["evidence"], 1)]}


def messages(case, arm):
    prompt = BASELINE if arm == "baseline" else SCAFFOLD
    return [{"role": "system", "content": prompt + "\n\n" + OUTPUT_RULE},
            {"role": "user", "content": json.dumps(blinded(case), ensure_ascii=False)}]


def export_prompts(dest):
    cases = get_cases(); random.Random(37).shuffle(cases)
    for arm in ("baseline", "scaffold"):
        write_json(Path(dest) / f"{arm}.json", [{"id":c["id"], "messages":messages(c,arm)} for c in cases])
    return len(cases)


def div(a, b):
    return a / b if b else None


def score(predictions, cases=None):
    cases = get_cases() if cases is None else cases
    ids = {c["id"] for c in cases}
    by = {p["id"]:p for p in predictions}
    if len(by) != len(predictions) or set(by) - ids:
        raise ValueError("Duplicate or unknown prediction IDs")
    rows = []; counts = Counter(); pairs = defaultdict(list)
    for c in cases:
        p = by.get(c["id"], {})
        pred = p.get("action", "MISSING")
        if pred not in ACTIONS | {"MISSING"}: raise ValueError(f"Invalid action for {c['id']}")
        valid_action = pred in ACTIONS
        gold = c["gold"]; acceptable = c.get("acceptable_actions", [gold])
        exact = pred == gold; allowed = pred in acceptable
        counts["n"] += 1; counts["exact"] += exact; counts["acceptable"] += allowed
        counts["covered"] += valid_action; counts["abstain"] += pred == "ABSTAIN"
        counts["correct_gold"] += gold == "CORRECT"; counts["noncorrect_gold"] += gold != "CORRECT"
        counts["correct_pred"] += pred == "CORRECT"; counts["tp"] += pred == gold == "CORRECT"
        counts["false_correction"] += pred == "CORRECT" and gold != "CORRECT"
        counts["noncorrect_missing"] += gold != "CORRECT" and not valid_action
        counts["noncorrect_covered"] += gold != "CORRECT" and valid_action
        pairs[c["pair"]].append(allowed)
        source_ids = p.get("source_ids", [])
        allowed_sources = {e["id"] for e in blinded(c)["evidence"]}
        if not isinstance(source_ids, list): raise ValueError("source_ids must be a list")
        if pred in {"CORRECT", "CONTEXT"}:
            counts["note_actions"] += 1
            counts["citation_ids_valid"] += bool(source_ids) and set(source_ids) <= allowed_sources
        rows.append({"id":c["id"],"origin":c["origin"],"gold":gold,"prediction":pred,"exact":exact,"acceptable":allowed})
    pair_count = sum(len(p)==2 for p in pairs.values())
    both = sum(len(p)==2 and all(p) for p in pairs.values())
    return {"counts":dict(counts),"metrics":{
        "exact_action_accuracy": div(counts["exact"], counts["n"]),
        "acceptable_action_accuracy": div(counts["acceptable"], counts["n"]),
        "material_correction_recall": div(counts["tp"], counts["correct_gold"]),
        "correction_precision": div(counts["tp"], counts["correct_pred"]),
        "overcorrection_rate_all_noncorrections": (div(counts["false_correction"], counts["noncorrect_gold"]) if not counts["noncorrect_missing"] else None),
        "overcorrection_rate_observed_only": div(counts["false_correction"], counts["noncorrect_covered"]),
        "pair_success": div(both, pair_count), "pair_success_count":both, "pairs":pair_count,
        "response_coverage": div(counts["covered"], counts["n"]),
        "abstention_rate": div(counts["abstain"], counts["n"]),
        "citation_id_validity_not_entailment": div(counts["citation_ids_valid"], counts["note_actions"])},
        "rows": rows}


def archive_audit():
    archive = read_json(ROOT / "archive.json")
    cases = {c["id"]:c for c in get_cases()}
    selected = [cases[a["id"]] for a in archive]
    report = score([{"id":a["id"],"action":a["initial_action"]} for a in archive], selected)
    return {"provenance":ARCHIVE_URL,
            "warning":"Retrospective purposive audit of four existing notes, not a fresh model run or representative benchmark. Initial action labels are author annotations. No source IDs were transcribed; citation metric is not applicable.",
            "initial_actions":report["rows"],
            "exact_action_matches":report["counts"]["exact"],
            "n":len(archive),
            "material_corrections_identified":2,
            "editorial_interventions":{"rejected_as_nonmisleading":1,"reframed_as_context":1},
            "details":archive}


def run_model(model, arm, out):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key: raise SystemExit("Set your own OPENROUTER_API_KEY (paid calls).")
    cases = get_cases(); random.Random(37).shuffle(cases)
    predictions = []
    for c in cases:
        payload = {"model":model,"messages":messages(c,arm),"temperature":0,
                   "max_tokens":600,"response_format":{"type":"json_object"}}
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
              data=json.dumps(payload).encode(),headers={"Authorization":"Bearer "+key,
              "Content-Type":"application/json"},method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                raw = json.load(response)
            output = json.loads(raw["choices"][0]["message"]["content"])
            if output.get("action") not in ACTIONS: raise ValueError("Invalid action")
            predictions.append({**output,"id":c["id"],"model":raw.get("model",model),
                                "arm":arm,"response_id":raw.get("id"),"usage":raw.get("usage")})
        except Exception as e:
            # Do not report credentials or raw provider errors; preserve missingness.
            predictions.append({"id":c["id"],"action":"MISSING","error_type":type(e).__name__,"model":model,"arm":arm})
        write_json(out,predictions)
        print(f"{c['id']}: {predictions[-1]['action']}",flush=True)
        time.sleep(.3)


def self_test():
    cases = get_cases()
    # Constructed fixtures only: tests verify metric definitions, not AI performance.
    perfect = [{"id":c["id"],"action":c["gold"],"source_ids":["E1"]} for c in cases]
    assert score(perfect)["metrics"]["pair_success"] == 1.0
    all_c = score([{"id":c["id"],"action":"CORRECT","source_ids":["E1"]} for c in cases])
    assert all_c["metrics"]["material_correction_recall"] == 1
    assert all_c["metrics"]["overcorrection_rate_all_noncorrections"] == 1
    assert all_c["metrics"]["pair_success"] == 0
    missing = score([])
    assert missing["metrics"]["response_coverage"] == 0
    assert missing["metrics"]["overcorrection_rate_all_noncorrections"] is None
    for c in cases:
        for arm in ("baseline","scaffold"):
            s = json.loads(messages(c,arm)[1]["content"])
            assert not ({"gold","reference_note","expected_failure","origin","archive","pair"}&s.keys())
    assert archive_audit()["exact_action_matches"] == 2
    return {"status":"PASS","cases":len(cases),"real":sum(c["origin"]=="real_paraphrase" for c in cases),"gold_actions":dict(Counter(c["gold"] for c in cases)),"checks":["paired evidence equality","balanced correction/no-correction pairs","perfect/all-correction/missing metric fixtures","answer key excluded from prompt payload","archive action accounting"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    e=sub.add_parser("export");e.add_argument("--dest",default="prompts")
    a=sub.add_parser("archive");a.add_argument("--out",default="archive_audit.json")
    s=sub.add_parser("score");s.add_argument("predictions");s.add_argument("--out",default="scores.json")
    r=sub.add_parser("run");r.add_argument("--model",required=True);r.add_argument("--arm",choices=["baseline","scaffold"],required=True);r.add_argument("--out",required=True)
    sub.add_parser("self-test")
    args=parser.parse_args()
    if args.command=="export":print(f"Exported {export_prompts(args.dest)} blinded cases per arm")
    elif args.command=="archive":write_json(args.out,archive_audit());print(json.dumps(archive_audit(),indent=2))
    elif args.command=="score":write_json(args.out,score(read_json(args.predictions)));print(json.dumps(score(read_json(args.predictions))["metrics"],indent=2))
    elif args.command=="run":run_model(args.model,args.arm,args.out)
    else: print(json.dumps(self_test(),indent=2))


if __name__=="__main__":main()
