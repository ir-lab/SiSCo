#!/usr/bin/env bash
# Headless SiSCo demo with a local open-weight LLM instead of the paid OpenAI API.
#   1. starts `ollama serve` (GPU if the container has one, CPU otherwise)
#   2. pulls DEMO_MODEL into $OLLAMA_MODELS (mount a volume there to keep it between runs)
#   3. registers it under the OpenAI model name SiSCo asks for (gpt-4-1106-preview), so the
#      upstream OpenAI client code runs unchanged against OPENAI_BASE_URL=http://127.0.0.1:11434/v1
#   4. runs docker/sisco_demo.py on the six problems of the paper's Table I
# Environment (defaults in brackets):
#   DEMO_MODEL [qwen2.5-coder:7b]  DEMO_TEMPERATURE [0.0]  DEMO_PROBLEMS [all: S,Z,U,O,R,K]
#   DEMO_MIN_OK [number of problems]  DEMO_OUT [new tempfile dir]
set -euo pipefail

REPO="${SISCO_ROOT:-/opt/sisco}"
MODEL="${DEMO_MODEL:-qwen2.5-coder:7b}"
ALIAS="gpt-4-1106-preview"   # llm_utils.py: model '4.0-turbo' -> 'gpt-4-1106-preview'
export DEMO_OUT="${DEMO_OUT:-$(mktemp -d -t sisco_demo_XXXXXX)}"
mkdir -p "${DEMO_OUT}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:11434/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local-ollama-no-key}"

echo "[demo] model=${MODEL} (served as ${ALIAS}) outputs in ${DEMO_OUT}"
ollama serve >"${DEMO_OUT}/ollama.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill "${OLLAMA_PID}" 2>/dev/null || true; wait "${OLLAMA_PID}" 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do
    ollama list >/dev/null 2>&1 && break
    sleep 1
done
ollama list >/dev/null
if ! ollama show "${MODEL}" >/dev/null 2>&1; then
    echo "[demo] pulling ${MODEL} ..."
    ollama pull "${MODEL}" 2>&1 | tr '\r' '\n' | grep -v -E '^pulling [0-9a-f]+: +[0-9]+%' | tail -n 3
fi
ollama cp "${MODEL}" "${ALIAS}"
ollama show "${ALIAS}" | sed -n '1,8p'
grep -m1 -o -E 'library=[A-Za-z0-9]+[^ ]* .*compute=[0-9.]+|inference compute.*' "${DEMO_OUT}/ollama.log" || true

set +e
PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}" python3 "${REPO}/docker/sisco_demo.py"
STATUS=$?
set -e
grep -E 'offloaded|inference compute' "${DEMO_OUT}/ollama.log" | head -n 2 || true
exit "${STATUS}"
