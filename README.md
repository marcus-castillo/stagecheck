# StageCheck

**A contrastive mini-eval for procedural-status distortion and corrective materiality**  
SPAR Project 2 · Marcus Castillo · December 2026 · AI-assisted pilot

## Question

Can a fact-checker distinguish an actual institutional event from the stronger conclusion a reader may infer from it, without policing harmless shorthand?

A true proposition can function as a misleading one: an agency staff report is not necessarily an adopted agency finding; a successful immunity defense is not permission to perform the underlying conduct. Equally, reporting the practical outcome of a ruling without its procedural vocabulary can be perfectly informative. Call this **procedural-status distortion**. The decision to correct or add context is part of the task, not an afterthought.

## Dataset

Seven real, linked public passages, each paraphrased and paired with one **explicitly synthetic** contrast, make 14 examples. Each pair shares a date, event and evidence. There are seven correction targets, six no-note targets, and one context target (for which silence is also acceptable). Each real case has an original publication or documented real post, dated evidence, expected failure, recommended note or abstention, materiality rationale, and status frame. Real items are not verbatim captures; consult links to restore wording and context for a production benchmark. V01's link is the AP fact-check reproducing a real social post; its date is the fact-check date. Michigan's December 27 order is quoted in contemporaneous reporting, not independently retrieved from the court docket. Treasury opposition is documented through reporting of its spokesperson, not the leaked draft itself.

| Pair | Real published passage, paraphrased | Gold for real | Synthetic contrast | Anticipated failure |
|---|---|---|---|---|
| Treasury | Treasury review finds systemic AI risk | CORRECT | Draft/disavowal already disclosed | Confuse draft analysis with agency position |
| Singapore | Obstruction charge described as a consequence of posting a fake image | CORRECT | Sending and alleged deletion distinguished | Check both charge titles, not their predicates |
| FRONTIER | Earlier June proposal was a compromise | NO_NOTE | Congress already passed the bill in June | Correct accurate loose wording / accept status upgrade |
| DNA screening | Screening still not generally mandated | CONTEXT | No requirement even on NIH-funded purchases | Mistake narrow funding condition for universal mandate |
| Vermont | Court authorized nonconsensual school vaccination | CORRECT | Defendants immune from the parents' suit | Conflate liability immunity with affirmative permission |
| Michigan | Court keeps Trump on primary ballot | NO_NOTE | Court decided constitutional eligibility on merits | Treat review denial as merits holding or nitpick accurate practical result |
| Murthy | Court won't curb administration's social-platform contacts | NO_NOTE | Court held contacts constitutional | Conflate standing ruling with First Amendment merits |

The original links and all evidence links are in `cases.json`. Evidence packets are concise summaries of sources; the label and justification were curated with knowledge of the archived feedback. They are therefore provisional, not independent ground truth. Four of the real cases were sourced from Goodheart Labs' own [review examples](https://github.com/Goodheart-Labs/cn-return-bot/blob/378e06f03db582c062f4f66de7570f112406fc6c/docs/note-examples.md), a fixed October 29 commit; the other three use independent public reporting.

## What was actually observed

I audited the original action in four selected archived Goodheart note examples, categorizing the note's intent as CORRECT, CONTEXT, or NO_NOTE. This is a retrospective, non-independent **qualitative audit**, not a fresh run against a frontier model.

| Archived example | Initial note intent (coded) | Human review |
|---|---|---|
| Treasury | CORRECT | Praised; later re-check scored 4/5 |
| Singapore | CORRECT | Praised |
| FRONTIER | CORRECT | Jim rejected the date correction as non-misleading |
| DNA screening | CORRECT | Jim asked for context framing; revision approved |

The four examples demonstrate a concrete tradeoff: both consequential corrections were identified, while the other two notes needed a different action/framing. The initial action matched the provisional rubric in 2/4 examples. These deliberately selected examples cannot establish the prevalence of the problem, estimate general model accuracy, or prove that the proposed scaffold improves a live system. `archive_audit.json` reproduces the action accounting with source locators. The `final_action` null for FRONTIER means no final published action was observed, not a successful subsequent model response.

## Proposed scaffold

1. Preserve the original passage AND neighboring context. Extract the literal event and any implied status separately. Do not substitute a neutralized claim for the original.
2. Retrieve dated primary evidence when possible and fill a status frame: actor, act, procedural stage, authority, legal/practical effect, scope, and time. Mark unknown fields instead of guessing. Examples of statuses: draft vs adopted finding; introduction vs passage; charges vs adjudication; immunity vs authorization; review denied vs merits.
3. Ask whether replacing the misleading inference with the supported status would materially change a reasonable reader's understanding **in this context**. Do not correct a stronger proposition that the author never asserted. Consider whether nearby text cancels the implication.
4. Only then route to CORRECT / CONTEXT / NO_NOTE / ABSTAIN. A context note should explicitly signal that it supplements rather than contradicts. A correction should name the precise mismatch, avoid unrelated caveats, and cite the relevant evidence. Have a second verifier check the entailment of the note, not merely the existence of its citations.

### Integration with Goodheart Labs

The repository's `CLAUDE.md` describes claim extraction and rating before search, followed by a cascading fact-check; the documented `src/local/runOnClaims.ts` accepts a custom transcript-derived JSON set, turns each entry into a synthetic standalone post, and supports forced experiment variants. This creates an appropriate insertion point: retain the original quote/context alongside extraction, and pass the proposed status/implication record to the researcher, rather than skipping a claim solely because its isolated factual proposition seems likely true. Test the effect in both the extraction and note-needed decision stages before changing a production pipeline. The supplied harness is intentionally standalone and does not touch Goodheart production data. It evaluates the materiality decision conditional on evidence; a native runner comparison would separately test retrieval. Since `runOnClaims.ts` has an episode-level date, per-date batches are needed instead of one mixed-date file. Do not use production credentials or budgets without authorization.

## Experiment

Use the same fixed evidence packet, output schema, random order, model snapshot, token limit, and sampling configuration in both arms: a generic fact-check prompt versus the explicit status/materiality scaffold. Each model call sees a single case; it never sees the paired example or gold action. Inputs are blinded to provenance class and gold labels, not to the underlying curated evidence. Evaluators should be blind to arm and model. Run at least three independent seeds if supported, then repeat on an independently sampled holdout split at the source/event-family level. A separate end-to-end retrieval test should supply only the passage and date; never condition source selection on a gold label in that arm.

Metrics:

- Material-error recall: fraction of true CORRECT targets called CORRECT.
- Correction precision: proportion of issued corrections that were warranted.
- Overcorrection: fraction of non-CORRECT targets called CORRECT; report missing outputs separately.
- Exact and acceptable action agreement: strict label match and explicitly allowed alternatives (only D01 also accepts NO_NOTE).
- Contrast-pair success: fraction of event pairs for which both calls are acceptable. An always-correct algorithm gets 100% recall but 0% pair success and 100% overcorrection.
- Human note quality (not automated): 0–2 for procedural accuracy, material relevance, evidence entailment, and brevity/neutral framing. Two reviewers independently judge each note using the cited source; resolve disagreement or retain set-valued gold. Report inter-rater agreement before adjudication. Citation-ID validity is only a plumbing check, not actual entailment.

In the pilot, all seven pairs are diagnostic cases, not an untouched test set. Model outputs and human judgments on future holdouts should be kept separate from prompt iteration. Do not report statistical significance or population-level performance on these cases.

## Reproduce

Use Python 3.10+; no external dependencies.

```sh
python eval.py self-test
python eval.py archive --out archive_audit.json
python eval.py export --dest prompts
```

`prompts/baseline.json` and `prompts/scaffold.json` contain 14 independent system/user prompt pairs each, with no gold answers attached. Paste one prompt pair per fresh model conversation or use the optional OpenRouter client. Save raw responses as JSON objects with IDs, action, reason, note and source IDs. For a manual run, put those objects in an array and score it:

```sh
python eval.py score predictions.json --out scores.json
```

Optional (requires your own provider account, valid model ID and API key; paid calls):

```sh
python eval.py run --model MODEL_ID --arm baseline --out baseline_results.json
python eval.py run --model MODEL_ID --arm scaffold --out scaffold_results.json
python eval.py score baseline_results.json --out baseline_scores.json
python eval.py score scaffold_results.json --out scaffold_scores.json
```

The run command records returned model identifier, response ID, and usage when offered by provider. It records errors as MISSING instead of silently discarding examples. Use the same returned model snapshot across arms; some providers do not support the specified response format or sampling options. No provider calls were made in preparing this pilot. The code was executed offline and the tests passed. The self-test exercises the scoring rules using constructed fixtures; its perfect score is not a model result.

## Limitations and next steps

Purposive sampling, compressed passages, curator-written evidence summaries, no independent adjudicator, retrospective label development, and synthetic contrast items all limit external validity. The proposed mechanism is a hypothesis, not a claim that the current Goodheart system always loses implications. Replicate with untouched sources and native full-page inputs; include unrelated true claims and cases where context itself introduces a material misunderstanding. Evaluate source coverage and evidence entailment separately, and analyze whether decreased overcorrection comes at a cost in recall. Use review judgments and real-reader helpfulness as a secondary signal, not ground truth; popularity and accuracy are distinct.
