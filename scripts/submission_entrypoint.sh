#!/bin/sh
set -u

if [ -z "${SUBMISSION_EXP:-}" ]; then
  echo "error: SUBMISSION_EXP is required" >&2
  exit 2
fi

exp="$SUBMISSION_EXP"
runtime_log="${RUNTIME_LOG_PATH:-/logs/runtime.log}"
runtime_log_dir="$(dirname "$runtime_log")"
runtime_fifo="${TMPDIR:-/tmp}/dataagent-runtime.$$"

trap 'rm -f "$runtime_fifo"' EXIT INT TERM
mkdir -p "$runtime_log_dir"
rm -f "$runtime_fifo"
mkfifo "$runtime_fifo"

tee "$runtime_log" <"$runtime_fifo" &
tee_pid=$!

python -m "dataagent.${exp}" "$@" >"$runtime_fifo" 2>&1
status=$?

wait "$tee_pid" 2>/dev/null || true

exit "$status"
