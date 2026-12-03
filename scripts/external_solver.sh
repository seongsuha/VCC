#!/bin/bash
# An external solver: a solver model the shared node does not serve, on an allocation of its own.
#
#   scripts/external_solver.sh start [--node HOST]   hold an allocation if none is held, start the model
#   scripts/external_solver.sh status                unallocated, pending, starting, down or ready
#   scripts/external_solver.sh stop                  stop the model and keep the allocation
#   scripts/external_solver.sh release               cancel the allocation, after stop
set -euo pipefail
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PROJECT_ROOT
CONDA_PROFILE="${CONDA_PROFILE:?CONDA_PROFILE must be set}"
CONDA_ENV="${CONDA_ENV:?CONDA_ENV must be set}"
export TMPDIR="$PROJECT_ROOT/tmp"
mkdir -p "$TMPDIR"
# shellcheck disable=SC1090
source "$CONDA_PROFILE"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
exec python -m evosearch.external_solver "$@"
