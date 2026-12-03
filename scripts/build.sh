#!/bin/bash
# One build, from nothing to a merged manifest, inside the shared node's allocation.
#
#   srun --jobid=$NODE_JOB_ID --overlap --gres=none ... scripts/build.sh flat_es --sport basketball --video-mode oracle --game-set 18-19_to_22-23 --stage all
#   ... scripts/build.sh --candidate FILE --execution REF --stage derive      then, in another mode,
#   ... scripts/build.sh --candidate FILE --execution REF --stage index
#
# **Every build is one execution, `<build_id>/<build_exec_id>`.** Given `--execution`, the script
# builds that one; given `--sport`, `--video-mode` and `--game-set` instead, it creates a new execution first and
# prints its reference. The index stage always takes `--execution`: it builds what a deriving stage
# created. What an execution is built from — mode, corpus root, scope, namespace — is read from its own
# record by every command, so `--sport`, `--video-mode`, `--game-set`, `--scope`, `--namespace` and `--build-id`
# apply only to a new one.
#
# `evosearch/loop/rebuild.py` composes that srun for a candidate's rebuild, so the path a candidate
# takes and the path a person takes are one path. The script refuses to run anywhere but in the
# allocation.
#
# The four commands underneath are the ones `evo build` takes, in the order it requires:
#
#     prepare     create the execution's indices, once                               stage derive
#     derive      sources → derive → one file per slice                              stage derive
#     shards × n  read a slice, embed, index, one GPU each                           stage index
#     merge       add the manifests up and verify the sum                            stage index
#
# **Two stages, because they may need different modes.** A derive that calls the build-time model
# needs the model servers, and the embedding shards need every card, so the run-group coordinator
# runs `--stage derive`, switches the node, and runs `--stage index`. A build that needs only one of
# them runs `--stage all`. A representation that declares no index is built whole in `derive`.
#
# **The script does not touch the node's mode.** The coordinator sets it before calling.
#
# **What it measures is the build's cost**: each stage is timed inside itself and recorded, and the
# sum is stamped onto the manifest when the build is complete. Waiting for the lock, the node or a
# mode switch falls between stages and is never part of it.
#
# `--execution` goes into every command because each is its own process.
set -euo pipefail
# The status of every refusal that is not the build's doing — no node, the wrong allocation, the lock
# held, a stage this build does not have. `evosearch/loop/rebuild.py` reads it as ours, not the
# candidate's.
NOT_STARTED=75
PROJECT_ROOT="${PROJECT_ROOT:?PROJECT_ROOT must be set}"
CONDA_PROFILE="${CONDA_PROFILE:?CONDA_PROFILE must be set}"
CONDA_ENV="${CONDA_ENV:?CONDA_ENV must be set}"
STATE="$PROJECT_ROOT/scratch/node.env"

USAGE="usage: build.sh <representation>|--candidate FILE --stage derive|index|all (--execution REF | --sport S --video-mode oracle|default --game-set G [--scope X] [--namespace NS] [--build-id ID]) [--shards N]"
REPR=""
[[ "${1:-}" == --* ]] || { REPR="${1:?$USAGE}"; shift; }
SCOPE=""; SHARDS=1; BUILD_ID=""; CANDIDATE=""; NAMESPACE=""
STAGE=""; EXECUTION=""; SPORT=""; VIDEO_MODE=""; GAME_SET=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --scope)        SCOPE="$2"; shift 2 ;;
        --namespace)    NAMESPACE="$2"; shift 2 ;;
        --shards)       SHARDS="$2"; shift 2 ;;
        --build-id)     BUILD_ID="$2"; shift 2 ;;
        --candidate)    CANDIDATE="$2"; shift 2 ;;
        --stage)        STAGE="$2"; shift 2 ;;
        --execution)    EXECUTION="$2"; shift 2 ;;
        --sport)        SPORT="$2"; shift 2 ;;
        --video-mode)   VIDEO_MODE="$2"; shift 2 ;;
        --game-set)     GAME_SET="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; echo "$USAGE" >&2; exit $NOT_STARTED ;;
    esac
done
case "$STAGE" in derive|index|all) ;; *) echo "--stage is derive, index or all" >&2; exit $NOT_STARTED ;; esac
if [[ -n "$EXECUTION" ]]; then
    if [[ -n "$SPORT$VIDEO_MODE$GAME_SET$SCOPE$NAMESPACE$BUILD_ID" ]]; then
        echo "--sport, --video-mode, --game-set, --scope, --namespace and --build-id are fixed when an execution is created; $EXECUTION has them" >&2
        exit $NOT_STARTED
    fi
elif [[ -z "$VIDEO_MODE" ]]; then
    echo "name the build execution with --execution, or give --video-mode to create one" >&2; exit $NOT_STARTED
elif [[ -z "$GAME_SET" ]]; then
    echo "a new execution needs --game-set, one that configs/corpora.yaml names" >&2; exit $NOT_STARTED
elif [[ -z "$SPORT" ]]; then
    echo "a new execution needs --sport, one that configs/corpora.yaml names" >&2; exit $NOT_STARTED
elif [[ "$STAGE" == index ]]; then
    echo "the index stage builds an existing execution; give it --execution" >&2; exit $NOT_STARTED
fi

[[ -f "$STATE" ]] || { echo "no node is held: $STATE is absent" >&2; exit $NOT_STARTED; }
# shellcheck disable=SC1090
source "$STATE"
if [[ "${SLURM_JOB_ID:-}" != "$NODE_JOB_ID" ]]; then
    echo "build.sh runs inside the node allocation (job $NODE_JOB_ID), and this is ${SLURM_JOB_ID:-no job}." >&2
    echo "  srun --jobid=$NODE_JOB_ID --overlap --nodes=1 --ntasks=1 --gres=none ... scripts/build.sh ..." >&2
    exit $NOT_STARTED
fi

[[ -f "$CONDA_PROFILE" ]] || { echo "no conda profile at $CONDA_PROFILE" >&2; exit $NOT_STARTED; }
# shellcheck disable=SC1090
source "$CONDA_PROFILE" && conda activate "$CONDA_ENV"
SETTINGS=$(cd "$PROJECT_ROOT" && python -m evosearch.node settings) || exit $NOT_STARTED
eval "$SETTINGS"

WHAT=()
[[ -n "$REPR" ]] && WHAT+=("$REPR")
[[ -n "$CANDIDATE" ]] && WHAT+=(--candidate "$CANDIDATE")

evo() { (cd "$PROJECT_ROOT" && python -m evosearch.cli build "$@"); }

if [[ -z "$EXECUTION" ]]; then
    NEW=(--new-execution --sport "$SPORT" --video-mode "$VIDEO_MODE" --game-set "$GAME_SET")
    [[ -n "$SCOPE" ]] && NEW+=(--scope "$SCOPE")
    [[ -n "$NAMESPACE" ]] && NEW+=(--namespace "$NAMESPACE")
    [[ -n "$BUILD_ID" ]] && NEW+=(--build-id "$BUILD_ID")
    CREATED=$(evo "${WHAT[@]}" "${NEW[@]}") || { echo "$CREATED" >&2; exit 1; }
    echo "$CREATED"
    EXECUTION=$(tail -n 1 <<<"$CREATED")
    [[ "$EXECUTION" =~ ^[^/[:space:]]+/[^/[:space:]]+$ ]] \
        || { echo "could not read the new execution from: $CREATED" >&2; exit 1; }
fi
echo "execution: $EXECUTION"

COMMON=("${WHAT[@]}" --execution "$EXECUTION")

# Times one stage of the build and records it, so the build's cost is the sum of its stages.
stage() {
    local name=$1 began=$SECONDS
    shift
    echo
    echo "── $name ──"
    "$@"
    evo "${COMMON[@]}" --record-stage "$name" $((SECONDS - began))
}

# **One build at a time on the node.** The coordinator runs builds one after another, so finding the
# lock held means two were started at once, and that is a fault to report rather than a queue to wait
# in.
mkdir -p "$PROJECT_ROOT/scratch"
exec {lock}>"$PROJECT_ROOT/scratch/build.lock"
flock -n "$lock" || { echo "another build holds the node's build lock, which only a coordinator fault can cause" >&2; exit $NOT_STARTED; }

echo "building ${REPR:-$CANDIDATE} ($EXECUTION) on $NODE_HOST — stage $STAGE, $SHARDS shard(s)"

# Whether this representation writes an index decides the shape of the build. Asked through
# `--dry-run` because a candidate's representation lives in the file this script was handed. A dry
# run that fails stops the build: its silence and "declares nothing" are the same text.
if ! DECLARES=$(evo "${COMMON[@]}" --dry-run 2>&1); then
    echo "$DECLARES" >&2
    echo "  the build could not be described, so which shape to run is unknown" >&2
    exit 1
fi
INDEXED=yes
[[ -n "$(awk '/^  declares /{$1=""; print}' <<<"$DECLARES" | tr -d ' ')" ]] || INDEXED=

if [[ "$STAGE" == index && -z "$INDEXED" ]]; then
    echo "this build declares no index, so it has no index stage; it is built whole in --stage derive" >&2
    exit $NOT_STARTED
fi

if [[ "$STAGE" != index ]]; then
    evo "${COMMON[@]}" --reset-stages
    stage prepare evo "${COMMON[@]}" --prepare
    if [[ -n "$INDEXED" ]]; then
        stage derive evo "${COMMON[@]}" --derive --shards "$SHARDS"
    else
        # Both passes in one process: with no index there are no shards and no merge.
        stage derive evo "${COMMON[@]}"
    fi
fi

# The arguments as one quoted string, for the shell each shard runs in.
QUOTED=$(printf '%q ' "${COMMON[@]}")

index_shards() {
    local -a pids=() failed=()
    local i
    for ((i = 0; i < SHARDS; i++)); do
        srun --jobid="$NODE_JOB_ID" --overlap --nodes=1 --ntasks=1 --gpus=1 \
            --cpus-per-task="$SHARD_CPUS" --job-name="embed_${EXECUTION%%/*}_${i}" \
            --export=ALL,CUDA_VISIBLE_DEVICES="$i" \
            bash -c "source '$CONDA_PROFILE' && conda activate '$CONDA_ENV' \
                     && cd '$PROJECT_ROOT' \
                     && python -m evosearch.cli build ${QUOTED} --shard $i/$SHARDS" &
        pids+=("$!")
    done
    # One at a time, not a bare `wait`, which returns 0 whatever happened to the shards.
    for ((i = 0; i < SHARDS; i++)); do
        wait "${pids[$i]}" || failed+=("$i")
    done
    if ((${#failed[@]})); then
        echo "  shard(s) ${failed[*]} failed — merging anyway so the manifest names what is missing" >&2
    fi
}

if [[ "$STAGE" != derive && -n "$INDEXED" ]]; then
    stage index index_shards
    stage merge evo "${COMMON[@]}" --merge
fi

# Complete once the last stage this build has is done.
if [[ "$STAGE" != derive || -z "$INDEXED" ]]; then
    evo "${COMMON[@]}" --stamp-wall-s
fi
