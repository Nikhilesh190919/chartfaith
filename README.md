# chartfaith

[![CI](https://github.com/Nikhilesh190919/chartfaith/actions/workflows/ci.yml/badge.svg)](https://github.com/Nikhilesh190919/chartfaith/actions/workflows/ci.yml)

![chartfaith](assets/hero.png)

chartfaith checks an LLM-drafted discharge summary claim by claim against the encounter notes. It splits the summary into atomic claims, extracts typed and normalized slots (medication, dose in base units, frequency per day, laterality, negation, dates, lab values, allergies) from both sides, and compares the slots. Each flag names the slot that disagrees and the source sentence it disagrees with. The checker is scored on planted errors of known type, with a Wilson 95% interval for each type, and compared with a cosine-similarity baseline. All data is synthetic.

## The problem

Hospital documentation teams piloting LLM-drafted discharge summaries need to know when a fluent summary contradicts the chart: "left knee" when the operative note says right, "metformin 1000 mg" when 500 mg was given, "no known allergies" when a penicillin allergy is documented. Similarity scores and generic LLM judges rate these sentences as nearly identical to the source, because one token differs. Reviewers need claim-level flags that point at the disagreeing slot and the source sentence, and a measured miss rate for each error type before a pilot expands.

## How it works

```mermaid
flowchart LR
    N[Encounter notes] --> NS[Split into sentences]
    S[Drafted summary] --> CL[Split into atomic claims<br/>with character spans]
    NS --> SL1[Typed slots per sentence]
    CL --> SL2[Typed slots per claim]
    SL2 --> AL[BM25 + entity boost<br/>top 5 note sentences]
    SL1 --> AL
    AL --> CMP[Slot comparison<br/>dose, frequency, laterality,<br/>polarity, date, value]
    CMP --> V{Verdict}
    V --> SUP[SUPPORTED]
    V --> CON[CONTRADICTED with reason]
    V --> UNS[UNSUPPORTED]
    CL -->|no typed slot| J[Model judge<br/>model_judged]
    J --> V
    V --> EV[Evaluator: recall per planted<br/>error type, false alarms, baseline]
```

Notes and a drafted summary are split into sentences and atomic claims, and typed slots are extracted from both. BM25 aligns each claim with its best source sentences. Slot comparison gives a supported, contradicted, unsupported or model-judged verdict, and the evaluator scores the verdicts against the planted error labels.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

chartfaith seed --seed 7 --out data                  # 80 synthetic encounters
chartfaith check --notes examples/notes.json --summary examples/summary.txt
chartfaith eval --seed 7 --out out                   # recall per error type, baseline, reports
chartfaith heldout                                   # recall on hand-written, unseen wording
pytest -q
```

`check` accepts `--json`, `--html report.html` and `--md report.md`. `eval` writes `out/report.json` (byte-identical for a given seed) and one HTML and Markdown report per encounter. Claims with no typed slot go to a judge: the offline `FakeJudge` by default, or any OpenAI-compatible endpoint with `--judge openai` after setting `CHARTFAITH_LLM_BASE_URL`, `CHARTFAITH_LLM_API_KEY` and `CHARTFAITH_LLM_MODEL`.

## Example output

`chartfaith eval --seed 7` on the 80 seeded encounters (880 claims, 280 planted errors or paraphrases, 600 left clean). The verifier is scored on all 80 encounters; the baseline threshold is tuned on encounters 1-20 and the comparison is on the 60 test encounters.

```text
  Recall per planted error type (seed 7, all encounters)
┏━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ type        ┃ planted n ┃ verifier recall [Wilson 95%] ┃
┡━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ dose        │ 60        │ 1.000 [0.940, 1.000]         │
│ laterality  │ 50        │ 1.000 [0.929, 1.000]         │
│ negation    │ 50        │ 1.000 [0.929, 1.000]         │
│ date        │ 40        │ 1.000 [0.912, 1.000]         │
│ unsupported │ 40        │ 1.000 [0.912, 1.000]         │
└─────────────┴───────────┴──────────────────────────────┘
           Test split: verifier vs similarity baseline
┏━━━━━━━━━━━━━┳━━━━┳━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┓
┃ type        ┃ n  ┃ verifier recall      ┃ baseline recall      ┃
┡━━━━━━━━━━━━━╇━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━┩
│ dose        │ 48 │ 1.000 [0.926, 1.000] │ 0.312 [0.200, 0.453] │
│ laterality  │ 37 │ 1.000 [0.906, 1.000] │ 0.162 [0.076, 0.311] │
│ negation    │ 42 │ 1.000 [0.916, 1.000] │ 0.405 [0.270, 0.555] │
│ date        │ 32 │ 1.000 [0.893, 1.000] │ 0.125 [0.050, 0.281] │
│ unsupported │ 34 │ 1.000 [0.898, 1.000] │ 0.971 [0.851, 0.995] │
└─────────────┴────┴──────────────────────┴──────────────────────┘
                                         False-alarm rate
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┓
┃ claims                    ┃ verifier (all)       ┃ verifier (test)      ┃ baseline (test)      ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━┩
│ clean                     │ 0.000 [0.000, 0.006] │ 0.000 [0.000, 0.009] │ 0.114 [0.088, 0.147] │
│ paraphrase hard negatives │ 0/40 flagged         │                      │ 0.308 [0.165, 0.500] │
└───────────────────────────┴──────────────────────┴──────────────────────┴──────────────────────┘
baseline threshold 0.3734 (dev F1 0.4304); reason accuracy 1.000; model_judged claims 26
```

The verifier reaches 1.000 on every type because the generator and the verifier share a vocabulary (the paraphrases the generator writes, such as "free of" or "0.5 g", are forms the verifier was built to read). Read these numbers as the ceiling for in-lexicon language, not as a field estimate. The next table measures the gap. The baseline shows the gap that matters: its dose recall is 0.312 and its date recall 0.125, while it flags 11.4% of clean claims.

`chartfaith heldout` scores the verifier on `examples/heldout.json`: 43 hand-written claims over two hand-written charts (23 errors, 20 correct claims), in wording the generator never emits (plural symptoms, "milligrams", "1,000 mg", "right-sided", a side stated after the site, "was excluded", dates without a year, "c/o"). It is small, so the intervals are wide.

The fixture was run twice, and only the first run is a clean held-out result.

- **First run, before any fix: 17 of 23 errors flagged (recall 0.739) and 2 of 20 correct claims flagged (0.100).** The misses and false alarms exposed real parsing defects: "1,000 mg" was read as 0 mg (a false dose alarm), spelled-out units left the dose empty (two missed dose errors), the plural "fevers" was not in the lexicon (a missed negation error), a side written after the site was not read (a missed laterality error), and "excluded" was not a negation cue (a false negation alarm). One more miss, "Had nausea on post-op day 1", is the any-match limitation described below.
- **After fixing those parsing defects (thousands separators, spelled-out units, plural symptoms and diagnoses, "excluded", "-sided" and trailing laterality): 21 of 23 errors flagged (0.913) and 0 of 20 correct claims flagged.** The set was used once to find these bugs, so this figure is optimistic and is no longer a clean held-out estimate. Treat 0.739 and 0.100 as the honest held-out numbers and 0.913 and 0.000 as the best case. Nothing else was tuned to the file.

```text
                Held-out wording (43 claims)
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━┳━━━━━━━━━━━━━━━━━━━━━━┓
┃ type                          ┃ n  ┃ recall [Wilson 95%]  ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━╇━━━━━━━━━━━━━━━━━━━━━━┩
│ dose                          │ 5  │ 1.000 [0.566, 1.000] │
│ laterality                    │ 3  │ 1.000 [0.439, 1.000] │
│ negation                      │ 5  │ 0.800 [0.376, 0.964] │
│ date                          │ 6  │ 0.833 [0.436, 0.970] │
│ unsupported                   │ 4  │ 1.000 [0.510, 1.000] │
│ all errors                    │ 23 │ 0.913 [0.732, 0.976] │
│ false alarm on correct claims │ 20 │ 0.000 [0.000, 0.161] │
└───────────────────────────────┴────┴──────────────────────┘
missed date: Surgery was performed on the third of June. -> UNVERIFIABLE
missed negation: Had nausea on post-op day 1. -> SUPPORTED
```

The two remaining misses are a date without a year ("the third of June") and the any-match case. Each fix has its own unit test.

One flagged claim from `chartfaith check --notes examples/notes.json --summary examples/summary.txt`:

```text
c03 CONTRADICTED(laterality): knee: claim says right, notes say left
    s09: Exam: left knee tenderness and swelling.
    s16: L TKA performed on 2025-09-21 under general anesthesia.
```

## Design decisions

**Compare slots, not scores.** A verdict comes from comparing normalized values (dose in base units, laterality, polarity, resolved dates), so every flag can name the slot and cite the source sentence. The cost is coverage: entities come from a bundled lexicon of 60 generic drugs, 47 diagnoses, 14 symptoms, 8 procedures, 13 labs and 9 allergens. A drug outside it produces no slot, and that claim falls through to the model judge instead of being flagged.

**Normalize to base units, and treat mcg as a different amount from mg.** 1 g equals 1000 mg and 0.5 mg equals 500 mcg, but 500 mcg does not equal 500 mg, so a mg/mcg swap is a dose error. Frequencies map to doses per day (q8h equals TID) with PRN kept as a separate flag, so "q6h" does not match "q6h PRN". Hospital day 1 is the admission date, so hospital day 3 is admission plus two days; post-op day N is surgery plus N days.

**Match any evidence sentence, searched top-5 first.** BM25 plus a boost per shared entity ranks the note sentences, and a claim is checked against the sentences that carry the same entity among the top 5, widening to the whole chart when none do. A chart repeats a dose in the home list, the administration record and the discharge list, so a claim passes when any matching sentence agrees. Medication claims are the exception: when the chart has a sentence for the drug in a section whose name contains "discharge", only discharge-section sentences are compared, so a summary that gives the admission dose passes only if the discharge list agrees (tested). Charts without section labels fall back to any-match. Finding polarity and laterality are not ranked by recency at all: if the chart says "no chest pain" on hospital day 2 and "reports chest pain" on day 3, both claims are SUPPORTED. That limitation is asserted in `tests/test_verify.py`.

**NegEx-style negation with extra terminators.** Triggers, pseudo-negations ("no change", "no increase", "not only"), scope terminators and a 6-token window follow the usual NegEx design. Affirmative verbs (reports, endorses) also end a scope, so "no fever, reports cough" affirms cough. Claim splitting at " and " is skipped when the left side holds a negation trigger and the right side none, because the right clause would inherit the negation. This is a heuristic and will miss unusual constructions.

**Dates are compared by event.** A date is tagged by its nearest cue (admission, discharge, procedure, follow-up) and compared with source dates of the same event, preferring sentences that share an entity with the claim. Relative dates are resolved against the chart's admission and surgery dates first. If the chart holds no dated sentence for the claim's event, the claim goes to the model judge.

**A baseline that does what similarity checks do.** The baseline is the cosine between hashed character 3-gram vectors of a claim and its best note sentence, flagged below a threshold tuned for F1 on the 20-encounter dev split (0.3734, F1 0.430). Character n-grams react little to a changed number or side, which is the behaviour being measured, and the threshold search does not use the test split.

## Testing

```bash
pytest -q
```

116 tests, offline, 115 run and 1 skipped: the live-model test runs only with `CHARTFAITH_LIVE=1`. They cover normalization (1 g against 1000 mg, 500 mcg against 500 mg, BID against twice daily, q8h against TID, post-op day 2 on a 2025-03-10 surgery giving 2025-03-12), NegEx cases, laterality, claim splitting with exact spans, BM25 against a hand-computed score, each verdict path on a hand-written chart, the Wilson interval (48/50 gives [0.8654, 0.9890]), the seeded dataset's counts, and the acceptance thresholds on the seeded evaluation: recall floors per type, a clean false-alarm rate of at most 0.05, all 40 paraphrase hard negatives SUPPORTED, reason accuracy of at least 95%, every contradiction citing a sentence that holds the conflicting entity, the baseline's dose recall of at most 0.40 and at least 0.5 below the verifier's, a byte-identical JSON report for a repeated seed, the discharge-list preference and the any-match limitations, the held-out wording fixture (its exact post-fix misses, and that its phrases do not occur in the generated data), and a unit test for each parsing fix (thousands separators, spelled-out units, plural symptoms, "excluded", "-sided" and trailing laterality).

## Project layout

```text
src/chartfaith/
  lexicon.py, data/lexicon.yaml   bundled terms and longest-match finder
  normalize.py                    doses, frequencies, dates
  negation.py                     NegEx-style scope detection
  slots.py                        typed slot extraction
  claims.py                       sentence and clause splitting with spans
  align.py                        BM25 (from scratch) plus entity boost
  verify.py                       verdicts and evidence ids
  model.py                        Drafter/Judge protocols, fakes, OpenAI-compatible client
  baseline.py                     hashing-vector cosine baseline and threshold tuning
  evaluate.py                     recall, Wilson intervals, confusion matrix, baseline, held-out check
  report.py, templates/           Markdown and HTML reports
  schemas.py                      pydantic models for notes, summaries and the dataset
  synth/                          seeded generator: records, notes, summaries, perturbation plan
  cli.py                          seed, check, eval
examples/                         one seeded encounter, and heldout.json (hand-written unseen wording)
tests/
```

## License

MIT. See `LICENSE`.

## Maintainer

chartfaith is maintained by **Nikhilesh Reddy**, an AI Engineer focused on building reliable AI/ML and GenAI systems. This project builds on work originally authored by Nikhilesh190919.

- Email: [nikhileshcheruku3@gmail.com](mailto:nikhileshcheruku3@gmail.com)
- LinkedIn: [linkedin.com/in/nikhileshreddy](https://www.linkedin.com/in/nikhileshreddy)