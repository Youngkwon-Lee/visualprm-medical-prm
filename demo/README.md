# Demo data

`pathvqa_demo.json` lets the browser UI run in **Demo Mock** mode with no API key
and no backend. The UI replays these precomputed rollout results instead of calling
a model.

## Where the numbers come from

Every score in this file is a projection of a real rollout file that is committed
to this repository:

- `runpod_data/pathvqa_visualprm_style_vlm100_step_level.jsonl` — 454 step-level
  rows from a PathVQA run with 2 solutions per case and `k = 4` Monte Carlo
  rollouts per step prefix (99 completed cases).
- `pathvqa_for_app.json` — the case list the UI loads, used here only to keep the
  question text and option order aligned with each case id.

Nothing is hand-written or simulated: `mc_score` is `rollout_success / rollout_total`
copied from the step-level row.

## Rebuild or extend it

```bash
python build_demo_payload.py \
  --input runpod_data/pathvqa_visualprm_style_vlm100_step_level.jsonl \
  --cases-file pathvqa_for_app.json \
  --max-cases 6 \
  --prefer-mixed \
  --output demo/pathvqa_demo.json
```

`--prefer-mixed` picks cases that contain both a correct and an incorrect solution,
which makes the labeling and review screens easier to demo.

To add another dataset, write the same JSONL shape, pick the matching
`*_for_app.json` case list, and add the dataset key plus the generated file name to
`DEMO_RESULT_SOURCES` in `app.js`. Without a bundled payload, the UI falls back to
the legacy result file names listed there (for example a local
`pathvqa_test_results_onecase_4s_16k.json` from your own run).

## Payload shape

```json
{
  "cases": [
    {
      "id": "pathvqa_000008",
      "question": "is edema present?",
      "options": ["Yes", "No"],
      "gold": 1,
      "solutions": [
        {
          "final_answer_letter": "A",
          "final_answer_correct": false,
          "steps": [{"title": "...", "text": "..."}],
          "step_results": [
            {"title": "...", "text": "...", "success": 2, "total": 4, "mc_score": 0.5, "label": "+"}
          ]
        }
      ]
    }
  ]
}
```
