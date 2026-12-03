#!/bin/bash
# Hold the shared GPU node. It starts in mode `down`, with no service running.
#
#   scripts/start_node.sh [--time 2:00:00] [--node <host>]
#
# --time  overrides the job's time limit. A SLURM job's limit cannot be raised afterwards, so use a
#         short one until the node has been seen to work.
# --node  pin the allocation. Without it SLURM picks any node in the partition.
#
# Refuses while a node is already held: the project has one, and two would each claim to be it.
set -euo pipefail
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONDA_PROFILE="${CONDA_PROFILE:?CONDA_PROFILE must be set, e.g. ~/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:?CONDA_ENV must be set, e.g. vcc}"
LOGS="$PROJECT_ROOT/scratch/slurm_logs"; mkdir -p "$LOGS"

if [[ -f "$PROJECT_ROOT/scratch/node.env" ]]; then
    echo "a node is already held:" >&2
    cat "$PROJECT_ROOT/scratch/node.env" >&2
    exit 1
fi

EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --time) EXTRA+=(--time="$2"); echo "time limit: $2"; shift 2 ;;
        --node) EXTRA+=(--nodelist="$2"); echo "pinned to: $2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 1 ;;
    esac
done

JOB=$(sbatch --parsable "${EXTRA[@]}" \
    --output="$LOGS/node_%j.out" --error="$LOGS/node_%j.err" \
    --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",CONDA_PROFILE="$CONDA_PROFILE",CONDA_ENV="$CONDA_ENV" \
    "$PROJECT_ROOT/slurm/node.slurm")

cat <<EOF
submitted $JOB
  watch    squeue -j $JOB
  log      tail -f $LOGS/node_${JOB}.out
  mode     scripts/node_mode.sh status
  release  scancel $JOB

scratch/node.env appears once the job is running.
EOF
