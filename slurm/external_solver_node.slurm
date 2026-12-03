#!/bin/bash
# Hold the external solver's allocation without starting a model; resources come from its submission.
set -euo pipefail
: "${PROJECT_ROOT:?PROJECT_ROOT must be set}"
exec bash "$PROJECT_ROOT/scripts/external_solver.sh" hold
