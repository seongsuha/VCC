#!/bin/bash
# One build, start to finish, as a step inside the held node.
#
#   scripts/build_on_node.sh raw_files --sport basketball --video-mode oracle --game-set 18-19_to_21-22 [--shards 8]
#
# Takes build.sh's arguments and adds `--stage all`. Puts the node down first, because the embedding
# shards need every card. The last line printed is the build's reference,
# <build_id>/<build_exec_id>, which an experiment names as its `build_id`.
set -euo pipefail
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONDA_PROFILE="${CONDA_PROFILE:?CONDA_PROFILE must be set}"
CONDA_ENV="${CONDA_ENV:?CONDA_ENV must be set}"
STATE="$PROJECT_ROOT/scratch/node.env"

[[ -f "$STATE" ]] || { echo "no node is held; start one with scripts/start_node.sh" >&2; exit 1; }
# shellcheck disable=SC1090
source "$STATE"
# shellcheck disable=SC1090
source "$CONDA_PROFILE" && conda activate "$CONDA_ENV"
CPUS=$(cd "$PROJECT_ROOT" && python -c "from evosearch import node; print(node.settings()['BUILD_CPUS'])")

"$PROJECT_ROOT/scripts/node_mode.sh" down
exec srun --jobid="$NODE_JOB_ID" --overlap --nodes=1 --ntasks=1 --cpus-per-task="$CPUS" --gres=none \
     --job-name=build --export=ALL,PROJECT_ROOT="$PROJECT_ROOT" \
     "$PROJECT_ROOT/scripts/build.sh" "$@" --stage all
