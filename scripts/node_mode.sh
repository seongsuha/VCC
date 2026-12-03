#!/bin/bash
# Put the shared node in a mode, or say which mode it is in.
#
#   scripts/node_mode.sh status    eval, model or down, read from the running step names
#   scripts/node_mode.sh down      stop every service step and wait until every card is free
#   scripts/node_mode.sh eval      from down: start the agent and tool servers, wait until they answer
#   scripts/node_mode.sh model     from down: start the build-model servers, wait until they answer
#
# During a run only the run-group coordinator calls this. Embedding shards need no mode of their own:
# they run with the node down.
#
# **The mode is never written down.** It is the set of named service steps in the allocation, so it
# cannot disagree with what is running. A set that is no mode's complete set — a server that died, a
# switch that was interrupted — is reported as such and has to be taken down.
#
# **Entering a mode requires down**, so two modes' services are never on the cards at once.
#
# **Free memory is the release condition, not a closed port.** A port stops answering while the
# process still holds its weights. Each reading of the cards is itself a step in the allocation, so
# every reading is bounded and an unreadable card counts as not free.
#
# **Never leaves eval while evaluation workers are on the node.** A mode switch would take the cards
# and the services from under them, so finding one is a refusal.
#
# **A step that uses no GPU asks for none, with `--gres=none`.** A step that names no GPUs is given all
# of the job's, and waits while any service holds one.
#
# Every command prints its duration and exits non-zero with the reason when it cannot finish.
set -euo pipefail
shopt -s inherit_errexit
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONDA_PROFILE="${CONDA_PROFILE:?CONDA_PROFILE must be set}"
CONDA_ENV="${CONDA_ENV:?CONDA_ENV must be set}"
STATE="$PROJECT_ROOT/scratch/node.env"
LOGS="$PROJECT_ROOT/scratch/service_logs"; mkdir -p "$LOGS"
COMMAND="${1:?usage: node_mode.sh status|down|eval|model}"

[[ -f "$CONDA_PROFILE" ]] || { echo "no conda profile at $CONDA_PROFILE" >&2; exit 1; }
# shellcheck disable=SC1090
source "$CONDA_PROFILE" && conda activate "$CONDA_ENV"
[[ -f "$STATE" ]] || { echo "no node is held: $STATE is absent. Start one with scripts/start_node.sh" >&2; exit 1; }
# shellcheck disable=SC1090
source "$STATE"
SERVICE_TMP_ROOT="$PROJECT_ROOT/tmp/services/$NODE_JOB_ID"

node_py() { (cd "$PROJECT_ROOT" && python -m evosearch.node "$@"); }
SETTINGS=$(node_py settings)
eval "$SETTINGS"
STARTED=$SECONDS

# The names of every step running in the allocation. squeue failing is not "no steps".
running_steps() {
    squeue -s -j "$NODE_JOB_ID" -h -o "%j" || { echo "squeue could not list the steps of $NODE_JOB_ID" >&2; exit 1; }
}

current_mode() {
    local steps
    steps=$(running_steps) || exit 1
    # shellcheck disable=SC2086
    node_py mode $steps
}

# The array the evaluation workers run as is named in slurm/evaluate.slurm.
workers_on_node() {
    squeue -u "$USER" -h -n evo_eval -w "$NODE_HOST" -o "%i" \
        || { echo "squeue could not list the evaluation workers" >&2; exit 1; }
}

cards_free() {
    local reading busy
    reading=$(timeout "$PROBE_S" srun --jobid="$NODE_JOB_ID" --overlap --nodes=1 --ntasks=1 \
                  --cpus-per-task=1 --gres=none --job-name=read_cards \
                  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null) || return 1
    [[ -n "$reading" ]] || return 1
    busy=$(awk -F', ' -v f="$FREE_MIB" '$2+0 > f {print $1}' <<<"$reading")
    [[ -z "$busy" ]]
}

take_down() {
    local services ids workers
    workers=$(workers_on_node)
    if [[ -n "$workers" ]]; then
        echo "evaluation workers are still on the node ($(echo $workers | tr '\n' ' ')); the node stays as it is" >&2
        exit 1
    fi
    services=$( (node_py launch eval; node_py launch model) | cut -f1 | paste -sd, -)
    ids=$(squeue -s -j "$NODE_JOB_ID" -h -o "%i %j" | awk -v names="$services" '
        BEGIN { n = split(names, list, ","); for (i = 1; i <= n; i++) wanted[list[i]] = 1 }
        ($2 in wanted) { print $1 }')
    for id in $ids; do
        echo "  stopping step $id"
        scancel --signal=KILL "$id"
    done
    local deadline=$((SECONDS + WAIT_S))
    until cards_free; do
        if (( SECONDS >= deadline )); then
            echo "the cards still hold memory, or could not be read, after ${WAIT_S} s" >&2
            exit 1
        fi
        sleep 10
    done
    # Remove only this worktree's service scratch for the held allocation.
    timeout "$PROBE_S" srun --jobid="$NODE_JOB_ID" --overlap --nodes=1 --ntasks=1 \
        --cpus-per-task=1 --gres=none --job-name=clear_tmp \
        bash -c 'rm -rf -- "$1"' bash "$SERVICE_TMP_ROOT" \
        || { echo "the servers' scratch could not be removed" >&2; exit 1; }
}

bring_up() {
    local mode=$1 step gpus cpus port tmp command ngpus prepare plan
    local -a pids=() ports=() steps=()
    plan=$(node_py launch "$mode")
    [[ -n "$plan" ]] || { echo "mode $mode starts no service" >&2; exit 1; }
    while IFS=$'\t' read -r step gpus cpus port tmp command; do
        ngpus=$(awk -F, '{print NF}' <<<"$gpus")
        prepare=""
        if [[ "$tmp" == local ]]; then
            printf -v prepare 'export TMPDIR=%q; mkdir -p "$TMPDIR" && cd "$TMPDIR" || exit 1;' \
                "$SERVICE_TMP_ROOT/$step"
            # Relative socket paths avoid the Unix-domain address length limit.
            prepare+=' export VLLM_RPC_BASE_PATH=.;'
        fi
        echo "  starting $step on gpus $gpus, port $port"
        # `setsid` so the server outlives this script.
        setsid srun --jobid="$NODE_JOB_ID" --overlap --nodes=1 --ntasks=1 --gpus="$ngpus" \
            --cpus-per-task="$cpus" --job-name="$step" \
            --export=ALL,CUDA_VISIBLE_DEVICES="$gpus" \
            bash -c "source '$CONDA_PROFILE' && conda activate '$CONDA_ENV' && $prepare exec env $command" \
            > "$LOGS/${step}_${NODE_JOB_ID}.log" 2>&1 &
        pids+=("$!"); ports+=("$port"); steps+=("$step")
    done <<<"$plan"

    local deadline=$((SECONDS + READY_S)) i
    for i in "${!ports[@]}"; do
        until curl -sf -m 5 -o /dev/null "http://${NODE_HOST}:${ports[$i]}/v1/models"; do
            if ! kill -0 "${pids[$i]}" 2>/dev/null; then
                echo "${steps[$i]} exited before it answered — see $LOGS/${steps[$i]}_${NODE_JOB_ID}.log" >&2
                exit 1
            fi
            if (( SECONDS >= deadline )); then
                echo "${steps[$i]} did not answer within ${READY_S} s — see $LOGS/${steps[$i]}_${NODE_JOB_ID}.log" >&2
                exit 1
            fi
            sleep 15
        done
        echo "  ${steps[$i]} answering on port ${ports[$i]}"
    done
}

case "$COMMAND" in
    status)
        current_mode
        ;;
    down)
        take_down
        echo "down after $((SECONDS - STARTED)) s"
        ;;
    eval|model)
        mode=$(current_mode)
        if [[ "$mode" != down ]]; then
            echo "the node is in $mode; take it down before entering $COMMAND" >&2
            exit 1
        fi
        bring_up "$COMMAND"
        echo "$COMMAND after $((SECONDS - STARTED)) s"
        ;;
    *)
        echo "unknown command: $COMMAND (status|down|eval|model)" >&2
        exit 1
        ;;
esac
