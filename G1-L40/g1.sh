#!/usr/bin/env bash
# Run on Linux from any directory. No job starts during setup.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$here"
runtime="$here/.runtime"
repo="$runtime/SuperMimic"
rev=a6ae3e2fb5231b0f1b99eb8d70c4cb1e2b8ba6c5
bin="$repo/.venv/bin"
export MUJOCO_GL=disable WANDB_MODE=disabled PYTHONNOUSERSITE=1
export UV_CACHE_DIR="$runtime/uv-cache" XDG_CACHE_HOME="$runtime/cache"
export TORCHINDUCTOR_CACHE_DIR="$runtime/inductor" TRITON_CACHE_DIR="$runtime/triton"
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=4
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
mode=${1:-help}
export ROBOT=${ROBOT:-G1}
export PM01_XML=${PM01_XML:-"$runtime/pm01-sdk/assets/resource/robot/pm01_edu/xml/serial_pm01_edu.xml"}
gpus=${GPUS:-0}
fail() { printf '%s\n' "$*" >&2; exit 2; }
case "$ROBOT" in
  G1) motion=${MOTION:-"$here/demo/run1_subject5.npz"} ;;
  PM01) motion=${MOTION:-"$here/demo/pm01_dance.npz"} ;;
  *) fail "ROBOT must be G1 or PM01" ;;
esac
task="SuperMimic-GenCoord-$ROBOT"

case "$mode" in
  setup)
    py=${PYTHON313:-/opt/conda/bin/python}
    "$py" -c 'import sys; assert sys.version_info[:2] == (3, 13), "need Python 3.13"'
    mkdir -p "$runtime"
    df -h "$runtime"
    if [[ ! -d "$repo/.git" ]]; then
      git clone --no-checkout https://github.com/Camtrixxx/SuperMimic.git "$repo"
      git -C "$repo" checkout --detach "$rev"
    fi
    [[ $(git -C "$repo" rev-parse HEAD) == "$rev" ]] || fail "Unexpected revision in $repo"
    uv="$runtime/tools/bin/uv"
    if [[ ! -x "$uv" ]]; then
      "$py" -m pip install --disable-pip-version-check --no-cache-dir --target "$runtime/tools" 'uv>=0.9'
    fi
    (cd "$repo" && "$uv" sync --frozen --no-dev --python "$py")
    # TensorBoard 2.20 imports pkg_resources. Keep this out of the training venv.
    "$uv" pip install --python "$bin/python" --target "$runtime/tb-tools" 'setuptools==80.9.0'
    PYTHONPATH="$runtime/tb-tools" "$bin/tensorboard" --version
    "$bin/python" -c 'import torch, mujoco, warp; print("Torch", torch.__version__, "CUDA", torch.version.cuda, "MuJoCo", mujoco.__version__); print("Devices", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); assert torch.cuda.is_available(); print(torch.ones(1, device="cuda").item())'
    "$bin/python" "$here/train_local.py" "$task" --help > "$runtime/train-help.txt"
    "$bin/sm-eval" --help > "$runtime/eval-help.txt"
    echo "Setup complete. No training was started."
    exit 0 ;;
  pm01)
    sdk="$runtime/pm01-sdk"
    if [[ ! -f "$PM01_XML" ]]; then
      git clone --filter=blob:none --no-checkout https://github.com/engineai-robotics/engineai_robotics_native_sdk.git "$sdk"
      git -C "$sdk" sparse-checkout set assets/resource/robot/pm01_edu
      git -C "$sdk" checkout --detach 6065bb219e3c15cbf93ab240fcfd737d6f007816
    fi
    source=${2:-"$here/data/dance.csv"}
    if [[ ! -f "$source" && -z "${2:-}" ]]; then
      mkdir -p "$here/data"
      curl --fail --location --retry 2 -o "$source" https://raw.githubusercontent.com/engineai-robotics/engineai_rl_lab/c53f7ec614e34f1ea514cefb935894082f3d4c2a/datasets/tracking/pm01/dance.csv
    fi
    exec "$bin/python" convert_pm01.py --input "$source" --xml "$PM01_XML" --output "$here/demo/pm01_dance.npz" ;;
  board)
    mkdir -p logs
    PYTHONPATH="$runtime/tb-tools" "$bin/tensorboard" --host 127.0.0.1 --port 6011 --logdir "$here/logs" --reload_interval 10 &
    board_pid=$!
    "$bin/python" dashboard.py --port 6010 &
    page_pid=$!
    trap 'kill "$board_pid" "$page_pid" 2>/dev/null || true' EXIT
    wait -n "$board_pid" "$page_pid"
    exit 0 ;;
  nccl)
    [[ "$gpus" =~ ^[0-3](,[0-3])+$ ]] || fail 'Select at least two GPUs'
    IFS=, read -r -a ids <<< "$gpus"
    [[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) -eq "${#ids[@]}" ]] || fail 'Repeated GPU'
    export CUDA_VISIBLE_DEVICES="$gpus"
    exec "$bin/python" -m torch.distributed.run --standalone --nproc-per-node "${#ids[@]}" check_nccl.py ;;
  check)
    export CUDA_VISIBLE_DEVICES="$gpus"
    exec "$bin/python" preflight.py "$motion" ;;
  convert)
    [[ -x "$bin/python" ]] || fail 'Run bash g1.sh setup first'
    shift
    exec "$bin/python" "$here/convert_lafan.py" "$@" ;;
  smoke|train|eval) ;;
  *) echo 'Usage: bash g1.sh setup | pm01 [CSV] | convert --out DIR CSV... | check | nccl | board | smoke | train | eval RUN_DIR'
     echo 'Set GPUS=0 or GPUS=0,1,2,3 and MOTION=/absolute/path/to/clip.npz or a quoted glob.'
     exit 2 ;;
esac
[[ "$gpus" =~ ^[0-3](,[0-3])*$ ]] || fail 'Use a comma-separated GPU list in 0..3'
IFS=, read -r -a ids <<< "$gpus"
n=${#ids[@]}
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) -eq "$n" ]] || fail 'Repeated GPU'
export CUDA_VISIBLE_DEVICES="$gpus"
if [[ "$mode" == eval ]]; then
  [[ "$n" == 1 && -f "${2:-}/run_config.json" ]] || fail 'Select one GPU and a training directory with run_config.json'
  [[ ! -d "$motion" ]] || fail 'Evaluate individual NPZ files, not the packed directory'
  cmd=("$bin/python" "$here/train_local.py" eval --task-id "$task" --run-dir "$2" --motion-file "$motion" --max-envs "${EVAL_ENVS:-512}" --output "$2/eval-$(date +%Y%m%d-%H%M%S)-$$.json")
else
  if [[ "$mode" == smoke ]]; then
    envs=512; buffer=256; last=1000; save=1000
  else
    envs=${ENVS:-2048}; buffer=${BUFFER:-1000}; last=${LAST:-40000}; save=${SAVE:-4000}
  fi
  for value in "$envs" "$buffer" "$last" "$save"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail 'Counts must be positive integers'
  done
  (( envs % 2 == 0 && buffer >= 10 && last % save == 0 )) || fail 'Use even ENVS, BUFFER >= 10 and LAST divisible by SAVE'
  case "$n" in
    1) lr=0.0002 ;; 2) lr=0.000282842712474619 ;;
    3) lr=0.000346410161513775 ;; 4) lr=0.0004 ;;
  esac
  name="${ROBOT}_${mode}_${n}gpu_$(date +%Y%m%d-%H%M%S)_$$"
  cmd=("$bin/python" -u -m torch.distributed.run --standalone --nproc-per-node "$n"
       "$here/train_local.py" "$task"
       --motion-file "$motion" --num-envs "$envs" --env.seed "${SEED:-0}"
       --runner.run-name "$name" --runner.actor-obs proprio --runner.history-length 10
       --runner.max-iterations "$((last+1))" --runner.save-interval "$save"
       --runner.buffer-size "$buffer" --runner.wm.batch-size "$((envs/2))"
       --runner.policy.batch-size "$envs" --runner.wm.lr "${LR:-$lr}" --runner.policy.lr "${LR:-$lr}")
  if [[ "${BONES:-0}" == 1 ]]; then
    [[ "$ROBOT" == G1 ]] || fail 'BONES preset is for the G1 dataset only'
    cmd+=(--runner.lr-schedule cosine --runner.lr-decay-iters 250000
          --runner.lr-final-ratio 0.03 --runner.clean-action-frac 0.5)
  fi
fi
printf 'CUDA_VISIBLE_DEVICES=%s ' "$gpus"
printf '%q ' "${cmd[@]}"
printf '\n'
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0
[[ -x "${cmd[0]}" ]] || fail 'Run bash g1.sh setup first'
[[ -e "$motion" ]] || compgen -G "$motion" >/dev/null || fail "Missing motion: $motion"
if [[ "$mode" == eval ]]; then
  exec "${cmd[@]}"
fi
mkdir -p logs/stdout
"${cmd[@]}" 2>&1 | tee "logs/stdout/$name.log"
if grep -q 'weight checksum spread .*DIVERGED' "logs/stdout/$name.log"; then
  fail 'DDP weight divergence detected. Check the log before using the checkpoint.'
fi
