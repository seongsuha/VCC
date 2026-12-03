#!/bin/bash
# One candidate over one shard of the question set. Eight of these run as an array.
#
# No GPUs. The workers are HTTP clients against the served models, so this contends for the model
# service rather than for the cluster — which is why an evaluation and a build never collide.
#SBATCH --job-name=evo_eval
# your cluster's GPU partition
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:?PROJECT_ROOT must be set}"
CONDA_PROFILE="${CONDA_PROFILE:?CONDA_PROFILE must be set}"
CONDA_ENV="${CONDA_ENV:?CONDA_ENV must be set}"
# tmp lives under the project, never elsewhere on the filesystem.
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/tmp}"
mkdir -p "$TMPDIR"

# Empty is meaningful: iteration 0 is the seed harness and has no candidate file.
EVO_CANDIDATE="${EVO_CANDIDATE-}"
EVO_MODEL="${EVO_MODEL-}"
EVO_MAX_TURNS="${EVO_MAX_TURNS-}"
EVO_MODEL_FAMILY="${EVO_MODEL_FAMILY-}"
EVO_AGENT_API_BASE="${EVO_AGENT_API_BASE-}"
EVO_OUT="${EVO_OUT:?EVO_OUT must be set}"
EVO_QUESTIONS="${EVO_QUESTIONS:?EVO_QUESTIONS must be set}"
EVO_QUESTION_TIMEOUT_S="${EVO_QUESTION_TIMEOUT_S:?EVO_QUESTION_TIMEOUT_S must be set}"
EVO_SHARDS="${EVO_SHARDS:-8}"
EVO_BUILD_ID="${EVO_BUILD_ID:-}"

[[ -f "$CONDA_PROFILE" ]] || { echo "no conda profile at $CONDA_PROFILE" >&2; exit 1; }
# shellcheck disable=SC1090
source "$CONDA_PROFILE" && conda activate "$CONDA_ENV"

SHARD="${SLURM_ARRAY_TASK_ID:?this script runs as an array}"
LOGS="$EVO_OUT/worker_logs"; mkdir -p "$LOGS"

echo "shard $SHARD of $EVO_SHARDS on $(hostname -s) | candidate ${EVO_CANDIDATE:-<seed>}"

# `--candidate` is the path to the candidate file — `<run>/workspace/candidates/iter_NNN/candidate.py`
# — and the runner finds the one agent class in it. `cd $PROJECT_ROOT` first, so the imports *inside*
# that file resolve against the installed package rather than the workspace's read-only copy.
cd "$PROJECT_ROOT"
python -m evosearch.eval.runner \
  --questions "$EVO_QUESTIONS" \
  --out "$EVO_OUT" \
  ${EVO_CANDIDATE:+--candidate "$EVO_CANDIDATE"} \
  ${EVO_BUILD_ID:+--build-id "$EVO_BUILD_ID"} \
  ${EVO_MODEL:+--model "$EVO_MODEL"} \
  ${EVO_MAX_TURNS:+--max-turns "$EVO_MAX_TURNS"} \
  ${EVO_MODEL_FAMILY:+--model-family "$EVO_MODEL_FAMILY"} \
  ${EVO_AGENT_API_BASE:+--agent-api-base "$EVO_AGENT_API_BASE"} \
  ${EVO_REPRESENTATION:+--representation "$EVO_REPRESENTATION"} \
  ${EVO_GENERATE:+--generate "$EVO_GENERATE"} \
  --question-timeout-s "$EVO_QUESTION_TIMEOUT_S" \
  --shard "$SHARD" \
  --of "$EVO_SHARDS" \
  2>&1 | tee "$LOGS/shard_${SHARD}.log"

echo "shard $SHARD done"
