#!/usr/bin/env bash
# run-agent.sh — launch ONE participant agent in a prepared run dir (cd clone,
# headless env), then chain score.sh. Usage:
#   run-agent.sh agy <run-dir>            (Antigravity CLI, default model)
#   run-agent.sh agy --model <id> <run>   (any --model pass-through, e.g. neon)
#   run-agent.sh ollama:<tag> <run-dir>   (ollama launch claude --model <tag>)
set -uo pipefail

# Resolve at entry, BEFORE any cd: a relative invocation path breaks later
# resolution once the script has cd'd into the clone (bash parses incrementally).
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

KIND=${1:?usage: run-agent.sh agy [--model <id>] <run-dir> | ollama:<tag> <run-dir>}
shift
MODEL_ARG=""
if [ "${1:-}" = "--model" ]; then MODEL_ARG="$2"; shift 2; fi
RUN=${1:?missing run-dir}
CLONE="$RUN/clone"
[ -d "$CLONE" ] || { echo "no clone at $CLONE" >&2; exit 2; }
[ -f "$RUN/TASK.md" ] || { echo "no TASK.md; run mk-run.sh first" >&2; exit 2; }

PROMPT="$(cat "$RUN/TASK.md")"
cd "$CLONE" || exit 2
# Identical headless launch env for every participant (rule 2 of rubric.md).
[ -f "$RUN/env.sh" ] && . "$RUN/env.sh"

case "$KIND" in
    agy)
        echo "[$(date +%H:%M:%S)] starting agy $MODEL_ARG (print mode)" > "$RUN/agent.log"
        if [ -n "$MODEL_ARG" ]; then
            ~/.local/bin/agy --dangerously-skip-permissions --model "$MODEL_ARG" \
                -p "$PROMPT" >> "$RUN/agent.log" 2>&1
        else
            ~/.local/bin/agy --dangerously-skip-permissions \
                -p "$PROMPT" >> "$RUN/agent.log" 2>&1
        fi
        RC=$?
        ;;
    ollama:*)
        TAG="${KIND#ollama:}"
        echo "[$(date +%H:%M:%S)] starting ollama launch claude --model $TAG" > "$RUN/agent.log"
        OLLAMA_API_KEY=$(cat "$HOME/.config/ollama/api_key") \
            ollama launch claude --model "$TAG" -- \
            --dangerously-skip-permissions -p "$PROMPT" >> "$RUN/agent.log" 2>&1
        RC=$?
        ;;
    *)
        echo "unknown participant kind: $KIND" >&2; exit 2 ;;
esac

echo "[$(date +%H:%M:%S)] agent finished rc=$RC" >> "$RUN/agent.log"
"$SCRIPT_DIR/score.sh" "$RUN"
