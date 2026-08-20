# dataagent

- https://dataagent.top/
- https://dataagent.top/rules

## Submission Packaging

The official submission is a gzipped Docker image archive. Build it with the project packaging script instead of
running `docker build` manually:

```bash
uv run python scripts/build_submission.py \
  --team-id <team_id> \
  --submission-version <N> \
  --exp c.v05
```

If only the numeric team number is convenient, use `--team-number` instead. It is normalized to `team<N>`:

```bash
uv run python scripts/build_submission.py \
  --team-number <number> \
  --submission-version <N> \
  --exp c.v05
```

The script creates:

- Docker image tag: `<team_id>:v<N>`
- Archive path: `dist/submissions/<team_id>_v<N>.tar.gz`

The script builds a temporary slim Docker context that contains only the selected experiment and its required shared
helper files. For `c.v05`, unrelated experiment directories such as `dataagent/a/**` and `dataagent/b/**`, tests,
backlog files, local data, `.env`, and generated archives are not copied into the image.

The script also checks the image/archive naming, `linux/amd64` build target, `MODEL_*` environment usage, official
`/input`, `/output`, and `/logs` paths, archive size limit, `docker save`/gzip output, `docker load`, and image config.

Use `--dry-run` to inspect the planned commands and preflight checks without running Docker:

```bash
uv run python scripts/build_submission.py \
  --team-id <team_id> \
  --submission-version <N> \
  --exp c.v05 \
  --dry-run
```

The official upload artifact is the generated `.tar.gz` file. Upload it to Google Drive, set sharing to
`Anyone with the link` / `Viewer`, then send the sharing link from the registered team leader email address.

Submit to:

```text
kddcup@hkust-gz.edu.cn
```

Use this email template:

```text
Subject: [KDDCup2026 Data Agents] Submission - <team_id> - v<N>

Team ID: <team_id>
Version: v<N>
Sharing link: <Google Drive sharing link>
```

Use the exact same `<team_id>` string in the email, Docker image tag, and archive filename. For example, if the package
was built with `--team-number 1683`, the normalized team id is `team1683`, so the archive should be
`team1683_v1.tar.gz` and the email subject should use `team1683`, not `1683`.

Keep the Google Drive file available and unchanged until the organizer sends the evaluation completion notification.

## Submission Image Run

The submission image is intended to run with no extra arguments. At evaluation time it reads tasks from `/input`, writes
predictions to `/output`, and writes runtime logs under `/logs`.

In submission mode, detailed per-attempt work artifacts, prepared task context, and reasoning summaries are kept out of
the mounted `/logs` directory. The mounted `/logs` directory is reserved for `runtime.log`, `run_config.json`, and compact
task status summaries, avoiding raw context copies or answer-bearing reasoning in organizer-visible logs.

After packaging, the equivalent local command shape is:

```bash
docker run --rm --platform linux/amd64 \
  --env MODEL_API_URL="$MODEL_API_URL" \
  --env MODEL_API_KEY="$MODEL_API_KEY" \
  --env MODEL_NAME="$MODEL_NAME" \
  -v "$PWD/data/public/input:/input:ro" \
  -v "$PWD/data/public/submission_output:/output" \
  -v "$PWD/data/runs/submission-local:/logs" \
  <team_id>:v<N>
```

This is the closest local check to submission mode. It does not pass `--dev`, so predictions are written directly to
`/output/task_<id>/prediction.csv`.

For a small smoke test, pass task filters after the image name. This is useful locally, but official evaluation runs the
image without these extra arguments:

```bash
docker run --rm --platform linux/amd64 \
  --env MODEL_API_URL="$MODEL_API_URL" \
  --env MODEL_API_KEY="$MODEL_API_KEY" \
  --env MODEL_NAME="$MODEL_NAME" \
  -v "$PWD/data/public/input:/input:ro" \
  -v "$PWD/data/public/submission_output:/output" \
  -v "$PWD/data/runs/submission-local:/logs" \
  <team_id>:v<N> \
  --task-ids task_86
```

If the model server runs on the host, containers usually need a host-reachable URL:

```bash
export MODEL_API_URL=http://host.docker.internal:8000/v1
export MODEL_API_KEY=dummy
export MODEL_NAME=qwen/qwen3.5-35b-a3b
```

On Linux, add the host gateway mapping if needed:

```bash
docker run --rm --platform linux/amd64 \
  --add-host host.docker.internal:host-gateway \
  --env MODEL_API_URL="$MODEL_API_URL" \
  --env MODEL_API_KEY="$MODEL_API_KEY" \
  --env MODEL_NAME="$MODEL_NAME" \
  -v "$PWD/data/public/input:/input:ro" \
  -v "$PWD/data/public/submission_output:/output" \
  -v "$PWD/data/runs/submission-local:/logs" \
  <team_id>:v<N> \
  --task-ids task_86
```

Local submission-mode validation is not identical to the official evaluator: local CPU/RAM, Docker runtime, model
endpoint behavior, and network policy may differ.

## Cleanup After Local Checks

Local submission-mode runs write predictions and logs to the mounted host directories. Remove them before a fresh check
if you want clean outputs:

```bash
rm -rf data/public/submission_output
rm -rf data/runs/submission-local
```

Packaging writes archives under `dist/submissions` by default:

```bash
rm -f dist/submissions/<team_id>_v<N>.tar.gz
```

Smoke-test archives created outside the repo can also be removed:

```bash
rm -rf /private/tmp/dataagent-submission-smoke
```

Remove local Docker images when they are no longer needed:

```bash
docker image rm <team_id>:v<N>
```

For fake smoke images used during development:

```bash
docker image rm team12:v999 team12:v1000 dataagent-cv05-submission-smoke:latest
```

## WIP: Local vLLM Metal server

```bash
source {VLLM_METAL_VENV_PATH}/bin/activate

VLLM_METAL_USE_PAGED_ATTENTION=1 \
VLLM_METAL_MEMORY_FRACTION=0.85 \
vllm serve mlx-community/Qwen3.5-35B-A3B-5bit \
  --host 127.0.0.1 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --served-model-name qwen/qwen3.5-35b-a3b \
  --max-model-len 65536 \
  --max-num-seqs 1 \
  --seed 1024 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --additional-config '{"turboquant": true, "k_quant": "q8_0", "v_quant": "q3_0"}'
```

```bash
export MODEL_API_URL=http://127.0.0.1:8000/v1
export MODEL_API_KEY=dummy
export MODEL_NAME=qwen/qwen3.5-35b-a3b
```

### Check the local server

```bash
curl -s http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer dummy" | jq .
```

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer dummy" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen/qwen3.5-35b-a3b",
    "messages": [
      {
        "role": "user",
        "content": "Reply with only: ok"
      }
    ],
    "max_tokens": 64,
    "temperature": 0,
    "seed": 1024,
    "chat_template_kwargs": {
      "enable_thinking": false
    }
  }' | jq .
```

## WIP: RunPod vLLM server

Pod template: vLLM latest (vllm/vllm-openai:0.22.1)

```
Qwen/Qwen3.5-35B-A3B --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --seed 1024 --served-model-name qwen3.5-35b-a3b --max-model-len 262144 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --trust-remote-code --media-io-kwargs '{"video": {"num_frames": 4}}' --gpu-memory-utilization 0.90 --max-num-seqs 64
```

- GPU: 1x RTX PRO 6000
- `Container disk`: 80GB
- `Volume disk`: 200GB
