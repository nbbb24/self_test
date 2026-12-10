#!/usr/bin/env bash

set -euo pipefail
set -m

if [[ -z "${ASCEND_MF_STORE_URL:-}" ]]; then
  printf 'ERROR: Set ASCEND_MF_STORE_URL to a reachable MemFabric store.\n' >&2
  exit 2
fi
export ASCEND_MF_STORE_URL
export ASCEND_MF_LOG_LEVEL="${ASCEND_MF_LOG_LEVEL:-0}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-/home/weights/Qwen3-32B-W8A8}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-32B}"
PREFILL_DEVICES="${PREFILL_DEVICES:-14}"
DECODE_DEVICES="${DECODE_DEVICES:-12}"
PREFILL_PORT="${PREFILL_PORT:-30000}"
DECODE_PORT="${DECODE_PORT:-40000}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-31000}"
ROUTER_PORT="${ROUTER_PORT:-50000}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1200}"

if [[ ! "$STARTUP_TIMEOUT" =~ ^[1-9][0-9]{0,5}$ ]]; then
  printf 'ERROR: STARTUP_TIMEOUT must be a positive integer in seconds (got %s).\n' "$STARTUP_TIMEOUT" >&2
  exit 2
fi
if ! command -v "$PYTHON_BIN" >/dev/null || ! command -v curl >/dev/null; then
  printf 'ERROR: Both %s and curl must be on PATH.\n' "$PYTHON_BIN" >&2
  exit 2
fi

LOG_DIR="${LOG_DIR:-$(mktemp -d)}"
mkdir -p "$LOG_DIR"
printf 'Logs and response: %s\n' "$LOG_DIR"

pids=()
cleanup() {
  local pid
  local deadline=$((SECONDS + 10))
  local running

  # A service can leave workers behind after its launcher has exited.
  for pid in "${pids[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || true
  done
  while (( SECONDS < deadline )); do
    running=0
    for pid in "${pids[@]}"; do
      if kill -0 -- "-$pid" 2>/dev/null; then
        running=1
        break
      fi
    done
    (( running )) || break
    sleep 1
  done
  for pid in "${pids[@]}"; do
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_for_health() {
  local name=$1 url=$2 pid=$3
  local deadline=$((SECONDS + STARTUP_TIMEOUT))

  printf 'Waiting for %s at %s\n' "$name" "$url"
  while (( SECONDS < deadline )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      printf 'ERROR: %s exited during startup. See %s/%s.log\n' "$name" "$LOG_DIR" "$name" >&2
      return 1
    fi
    if curl --noproxy '*' -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  printf 'ERROR: %s did not become healthy in %s seconds. See %s/%s.log\n' \
    "$name" "$STARTUP_TIMEOUT" "$LOG_DIR" "$name" >&2
  return 1
}

worker_args=(
  --model-path "$MODEL_PATH" --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0 --tp 1 --dp 1 --trust-remote-code
  --disaggregation-transfer-backend ascend --schedule-policy fcfs
)
prefill_url="http://127.0.0.1:$PREFILL_PORT"
decode_url="http://127.0.0.1:$DECODE_PORT"
router_url="http://127.0.0.1:$ROUTER_PORT"

ASCEND_RT_VISIBLE_DEVICES="$PREFILL_DEVICES" \
  "$PYTHON_BIN" -m sglang.launch_server "${worker_args[@]}" \
  --disaggregation-mode prefill --port "$PREFILL_PORT" \
  --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
  --chunked-prefill-size -1 --schedule-conservativeness 0.3 --disable-overlap-schedule \
  >"$LOG_DIR/prefill.log" 2>&1 &
pids+=("$!")

ASCEND_RT_VISIBLE_DEVICES="$DECODE_DEVICES" \
  "$PYTHON_BIN" -m sglang.launch_server "${worker_args[@]}" \
  --disaggregation-mode decode --port "$DECODE_PORT" >"$LOG_DIR/decode.log" 2>&1 &
pids+=("$!")

wait_for_health prefill "$prefill_url/health" "${pids[0]}"
wait_for_health decode "$decode_url/health" "${pids[1]}"

"$PYTHON_BIN" -m sglang_router.launch_router --pd-disaggregation \
  --prefill "$prefill_url" "$BOOTSTRAP_PORT" --decode "$decode_url" \
  --host 0.0.0.0 --port "$ROUTER_PORT" --log-level debug >"$LOG_DIR/router.log" 2>&1 &
pids+=("$!")
wait_for_health router "$router_url/health" "${pids[2]}"

"$PYTHON_BIN" - "$SERVED_MODEL_NAME" >"$LOG_DIR/request.json" <<'PY'
import json
import sys

json.dump(
    {
        "model": sys.argv[1],
        "messages": [{"role": "user", "content": "请介绍一下大语言模型的 prefill 和 decode 阶段"}],
        "temperature": 0,
        "max_tokens": 128,
    },
    sys.stdout,
)
PY

response="$LOG_DIR/response.json"
if ! curl --noproxy '*' --fail-with-body -sS --max-time 120 \
  -H 'Content-Type: application/json' --data-binary "@$LOG_DIR/request.json" \
  -o "$response" "$router_url/v1/chat/completions"; then
  printf 'ERROR: Chat completion request failed. Inspect %s and %s/router.log\n' "$response" "$LOG_DIR" >&2
  exit 1
fi

"$PYTHON_BIN" - "$response" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as response:
        result = json.load(response)
    content = result["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("message content is empty")
except (ValueError, KeyError, IndexError, TypeError) as error:
    sys.exit(f"ERROR: Invalid chat completion in {sys.argv[1]}: {error}")
PY
printf 'PASS: PD router returned a non-empty chat completion. Response: %s\n' "$response"
