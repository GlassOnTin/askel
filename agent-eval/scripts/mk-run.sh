#!/usr/bin/env bash
# mk-run.sh — cold-start run directory for one agent under test.
# Usage: mk-run.sh <agent-name> [baseline-rev] [origin-url]
# The clone is a SHALLOW single-commit fetch of the pinned revision: no future
# history, no protocol files, no solution commits visible to the agent.
set -euo pipefail

AGENT=${1:?usage: mk-run.sh <agent-name> [baseline-rev] [origin-url]}
REV=${2:-ff61c28}
ORIGIN=${3:-https://github.com/GlassOnTin/crucible.git}
RUNS_ROOT=${RUNS_ROOT:-$HOME/agent-eval-runs}
TS=$(date +%Y%m%d-%H%M)
RUN="$RUNS_ROOT/$TS-$AGENT"
# Resolve the pin to a full SHA through this protocol's own checkout (the script
# lives at <repo>/agent-eval/scripts/). Local shallow fetch is the offline fallback.
LOC_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
FULL_SHA=$(git -C "$LOC_REPO" rev-parse "$REV^{commit}" 2>/dev/null || echo "$REV")

mkdir -p "$RUN"
echo "Run dir: $RUN"

git init --quiet "$RUN/clone"
git -C "$RUN/clone" remote add origin "$ORIGIN"
if ! git -C "$RUN/clone" fetch --depth 1 --quiet origin "$FULL_SHA"; then
    echo "(origin sha-fetch unavailable; fetching from local $LOC_REPO)"
    git -C "$RUN/clone" fetch --depth 1 --quiet "$LOC_REPO" "$FULL_SHA"
fi
git -C "$RUN/clone" checkout --quiet FETCH_HEAD
git -C "$RUN/clone" status --short --branch | head -1

# Launch environment: identical for every model. Source this, THEN start the agent CLI.
cat > "$RUN/env.sh" <<'EOF'
# Identical headless launch environment. Usage: . ./env.sh && <agent-cli>
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
EOF

# The agent under test receives TASK.md verbatim. NEVER copy rubric.md alongside it.
cp "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/TASK.md" "$RUN/TASK.md"

cat <<EOF
Next steps:
  ( cd $RUN/clone && . ../env.sh && <agent-cli> )    # do the work
  $RUN/TASK.md                                        # paste or point the agent at this
  agent-eval/scripts/score.sh $RUN                    # after the agent finishes
EOF
