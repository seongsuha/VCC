#!/bin/bash
# The shared GPU node, held and idle. It starts no model.
#
# Services are started and stopped inside this allocation by `scripts/node_mode.sh`, as named steps,
# and builds and smoke gates run in it the same way. The allocation itself only says which job and
# which host it is, in scratch/node.env, and stays alive.
#
# Started by `scripts/start_node.sh`, which passes the three variables below.
#SBATCH --job-name=evo_node
# your cluster's GPU partition
#SBATCH --partition=gpu
#SBATCH --nodes=1
# These repeat `single_node.allocation` in configs/gpus.yaml: SLURM reads this header before any
# script runs. The check below stops a job whose header and file disagree.
#SBATCH --gpus=8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=14-00:00:00
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:?PROJECT_ROOT must be set}"
CONDA_PROFILE="${CONDA_PROFILE:?CONDA_PROFILE must be set}"
CONDA_ENV="${CONDA_ENV:?CONDA_ENV must be set}"
[[ -f "$CONDA_PROFILE" ]] || { echo "no conda profile at $CONDA_PROFILE" >&2; exit 1; }
# shellcheck disable=SC1090
source "$CONDA_PROFILE" && conda activate "$CONDA_ENV"

STATE="$PROJECT_ROOT/scratch/node.env"
mkdir -p "$(dirname "$STATE")"

python - "$PROJECT_ROOT/configs/gpus.yaml" "${SLURM_GPUS:-}" "${SLURM_CPUS_PER_TASK:-}" \
         "${SLURM_MEM_PER_NODE:-}" <<'EOF'
import sys, yaml
wanted = yaml.safe_load(open(sys.argv[1]))["single_node"]["allocation"]
mem = str(wanted["mem"])
mem_mb = int(mem[:-1]) * 1024 if mem.endswith("G") else int(mem)
granted = {"gpus": sys.argv[2], "cpus": sys.argv[3], "mem": sys.argv[4]}
expected = {"gpus": str(wanted["gpus"]), "cpus": str(wanted["cpus"]), "mem": str(mem_mb)}
differ = [f"{k}: header {granted[k] or 'unset'}, gpus.yaml {expected[k]}"
          for k in expected if granted[k] != expected[k]]
if differ:
    sys.exit("slurm/node.slurm and configs/gpus.yaml disagree — " + "; ".join(differ))
EOF

cat > "$STATE" <<EOF
# written by slurm/node.slurm while the allocation is held; read by evosearch/node.py
NODE_JOB_ID=$SLURM_JOB_ID
NODE_HOST=$SLURMD_NODENAME
NODE_STARTED=$(date -Iseconds)
EOF
echo "node held: job $SLURM_JOB_ID on $SLURMD_NODENAME, written to $STATE"

trap 'echo "releasing the node"; rm -f "$STATE"' EXIT TERM INT
while true; do sleep 300; done
