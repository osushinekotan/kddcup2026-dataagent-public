---
name: submission-packaging
description: Build and prepare KDD Cup Data Agents official submission archives for this repository. Use when the user asks to submit an experiment, create a dist/submissions tar.gz, verify a packaged Docker image, run a packaged-image smoke test, tag or push a submission tag, or draft the Google Drive upload and submission email instructions.
---

# Submission Packaging

Use this skill to produce a traceable official-style submission artifact from an experiment such as `d.v03`.
The workflow is intentionally strict: build the gzipped Docker archive, verify the packaged image, record traceability,
tag the exact commit, push the commit/tag when requested, then give the user the Drive upload and email text.

## Required Inputs

Identify or ask for:

- Experiment id, for example `d.v03`.
- Exact organizer-assigned team id, for example `team0042`. Prefer `--team-id` over `--team-number`; only use
  `--team-number` when the official team id is known to be exactly `team<N>` with no zero padding or other prefix details.
- Submission version, for example `v2`. Phase-2 versions start fresh from `v1` and are independent of Phase-1 versions.

If a previous archive exists for the same team, infer the next version only when the user clearly wants the next
submission. Otherwise ask before overwriting or incrementing. Do not use `--force` unless the user explicitly approves
overwriting an existing archive. Official versions must increment and cannot reuse a previously submitted version.

## Build Archive

Use the existing packaging script from the repository root, preferring the exact team id:

```bash
uv run python scripts/build_submission.py \
  --team-id <team_id> \
  --submission-version <N-or-vN> \
  --exp <major.vNN>
```

Only use `--team-number` when it preserves the organizer-assigned id exactly:

```bash
uv run python scripts/build_submission.py \
  --team-number <number> \
  --submission-version <N-or-vN> \
  --exp <major.vNN>
```

The expected outputs are:

- Docker image: `<team_id>:v<N>`
- Archive: `dist/submissions/<team_id>_v<N>.tar.gz`

The script already performs the main preflight checks, `linux/amd64` Docker build, `docker save | gzip`, archive size
check, `docker load`, and image config inspection. Treat a BuildKit warning about constant `FROM --platform=linux/amd64`
as known and non-fatal if the build/load checks pass.

## Verify Artifact

After packaging, run these checks and capture the important values for the final response and backlog:

```bash
ls -lh dist/submissions/<team_id>_v<N>.tar.gz
shasum -a 256 dist/submissions/<team_id>_v<N>.tar.gz
docker image inspect <team_id>:v<N> --format '{{json .Config.Env}} {{json .Config.Entrypoint}} {{json .Config.Cmd}}'
docker run --rm --platform linux/amd64 <team_id>:v<N> --help
```

Confirm:

- The archive exists and is below the official size limit.
- The archive is a Docker image archive produced by `docker save` and can be loaded with `docker load`.
- SHA256 is recorded.
- Image env contains `SUBMISSION_EXP=<experiment>`.
- Entrypoint is `scripts/submission_entrypoint.sh`.
- `--help` displays the selected experiment's CLI and expected defaults.
- Submission mode defaults to reading `/input`, writing one-level `/output/task_<id>/prediction.csv`, and writing
  organizer-visible logs under `/logs`.
- Code reads `MODEL_API_URL`, `MODEL_API_KEY`, and `MODEL_NAME` from runtime environment variables instead of hardcoding
  model service configuration.
- The image does not rely on external internet access during evaluation and does not run a non-Qwen primary solver LLM
  inside the container. Auxiliary retrieval/document models are acceptable only within the official hardware limits.

## Packaged-Image Smoke Test

Run at least one small public task using the packaged image in submission mode. Do not use Docker Compose and do not pass
`--dev`. Official evaluation starts the image with no extra arguments and expects it to traverse every `task_<id>`
directory under `/input`; `--task-ids` is only a local smoke-test filter.

```bash
mkdir -p /private/tmp/dataagent-submission-<experiment>-<task_id>/output
mkdir -p /private/tmp/dataagent-submission-<experiment>-<task_id>/logs

docker run --rm --platform linux/amd64 \
  --env MODEL_API_URL="$MODEL_API_URL" \
  --env MODEL_API_KEY="$MODEL_API_KEY" \
  --env MODEL_NAME="$MODEL_NAME" \
  -v "$PWD/data/public/input:/input:ro" \
  -v /private/tmp/dataagent-submission-<experiment>-<task_id>/output:/output \
  -v /private/tmp/dataagent-submission-<experiment>-<task_id>/logs:/logs \
  <team_id>:v<N> \
  --task-ids <task_id>
```

Choose an easy task that has been reliable in prior validation, such as `task_86`, unless the user requests a different
task. Verify:

- `docker run` exits with code 0.
- `/output/<task_id>/prediction.csv` exists.
- `prediction.csv` is UTF-8 standard CSV and parses successfully.
- `/output` contains only one level of `task_<id>` directories with `prediction.csv`, with no extra nested output
  directories.
- Mounted `/logs` contains lightweight submission logs such as `runtime.log`, `run_config.json`, and
  `<task_id>/result.json`; detailed private artifacts should remain under `/tmp/dataagent/...` inside the container.
- `run_config.json` has `dev=false`, `experiment=<experiment>`, and the expected selected task count.
- Organizer-visible logs do not contain leaked hidden/test data, gold answers, or answer-bearing private artifacts.

If local gold is available, score the smoke prediction:

```bash
uv run python -c "from pathlib import Path; from dataagent.<major>.<version>.eval import evaluate_task; s=evaluate_task('<task_id>','easy',Path('/private/tmp/dataagent-submission-<experiment>-<task_id>/output/<task_id>/prediction.csv'),Path('data/public/output/<task_id>/gold.csv')); print(s.model_dump_json())"
```

Do not claim official correctness from a smoke test; it only verifies packaging and one local task path.

## Record Traceability

Append the build and smoke-test summary to the experiment backlog task when one exists. Include:

- Build command.
- Archive path, size, SHA256.
- Image tag and `SUBMISSION_EXP`.
- Docker load / inspect / `--help` outcome.
- Packaged-image smoke command summary and local score if evaluated.

Commit any source or backlog changes before tagging. Commit message style in this repo requires an emoji prefix,
English text, and a `Co-Authored-By: Codex <codex@openai.com>` trailer for AI-created commits.

## Tag And Push

Use an annotated submission tag pointing at the commit that records the artifact:

```bash
git tag -a submission/<team_id>-v<N> \
  -m "Submission <team_id> v<N>: <experiment>" \
  -m "Archive: dist/submissions/<team_id>_v<N>.tar.gz" \
  -m "SHA256: <sha256>"
```

Verify:

```bash
git show --no-patch --decorate --format=fuller submission/<team_id>-v<N>
git status --short
```

When the user asks to push, push both the commit and tag:

```bash
git push origin main
git push origin submission/<team_id>-v<N>
```

or:

```bash
git push origin main submission/<team_id>-v<N>
```

## Final User Instructions

The final response should include:

- Archive path.
- SHA256.
- Image tag.
- Git commit and tag.
- Verification performed, including packaged-image smoke result.
- Push commands if not already pushed.
- Drive upload and email steps.

Provide this email template:

```text
To: kddcup@hkust-gz.edu.cn
Subject: [KDDCup2026 Data Agents] Submission - <team_id> - v<N>

Team ID: <team_id>
Version: v<N>
Sharing link: <Google Drive sharing link>
```

Remind the user to upload `dist/submissions/<team_id>_v<N>.tar.gz` to Google Drive, set sharing to
`Anyone with the link` / `Viewer`, keep the file unchanged until evaluation completes, and send from the registered
team leader email address. If practical, verify the Drive link is downloadable before sending.
