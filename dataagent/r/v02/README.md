# r.v02

Minor experiment based on `r.v01`: suspicious-positive second-pass retries plus final pass selection.

The r.v01 verification/second-pass pipeline is preserved. r.v02 changes the default policy so suspicious verifier
verdicts trigger a second pass again, then adds a q.v01-inspired final-selection judge that reviews all pass
predictions and chooses the official `prediction.csv`.

## Scope

- Suspicious retry is enabled by default: `--second-pass-suspicious` now defaults to true. Missing predictions still
  trigger retry as before.
- Final-selection agent (`final_select/`): after multiple pass predictions exist, a tool-equipped judge reviews
  pass tables, finalization metadata/code, semantic commits, verifier reviews, task evidence notes, and candidate
  diffs. It selects an existing pass; it does not merge columns or invent new values. If the judge cannot decide,
  fallback keeps the earliest pass as the stable baseline.
- Scheduler (`core/scheduler.py`): `first_pass` > `verify` > `second_pass` > `final_select`, FIFO within each class.
- Adoption (`core/passes.py`): second pass can still write an intermediate official prediction, but final selection
  writes the chosen pass back to the official `prediction.csv` and records the chosen pass in `adoption.json`.
- Dev reporting: `second_pass_report.csv` includes final-selection mode/error alongside pass and oracle scores.

## Per-task layout

```
<task_dir>/passes/
  pass_1/prediction.csv
  verify_1/{source_pack.json, verify_input.md, verdict.json, messages.json, work/}
  pass_2/{prediction.csv, second_pass_briefing.md, second_pass_result.json, work/, logs/, briefing/}
  final_select/{source_pack.json, final_selection_input.md, decision.json, messages.json, work/}
  adoption.json
```

In prod the pass subtree lives under `/tmp/dataagent/r.v02/<task_id>/`; compact copies of `verdict.json`,
`decision.json`, and `adoption.json` are mirrored to `/logs/<task_id>/`.

## CLI

- `--max-passes` (default 2, `1` disables verification/retries/final selection)
- `--no-second-pass`
- `--second-pass-suspicious / --no-second-pass-suspicious` (default true)
- `--verify-timeout-seconds` (default 600)
- `--final-selection-timeout-seconds` (default 600)

## Backlog

- task-194: primary tracking ticket
