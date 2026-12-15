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
if [[ "$mode" == config || "$mode" == train ]]; then
  GPUS=${GPUS:-0,1,2,3}
  BONES=${BONES:-1}
  SOLVER_ITERS=${SOLVER_ITERS:-20}
  EVAL_GPU=${EVAL_GPU:-3}
  export BONES
fi
gpus=${GPUS:-0}
fail() { printf '%s\n' "$*" >&2; exit 2; }
[[ "${ROBOT:-G1}" == G1 ]] || fail "Only Unitree G1 is supported"
motion=${MOTION:-"$here/demo/run1_subject5.npz"}
if [[ "${BONES:-0}" == 1 ]]; then
  motion=${MOTION:-"$here/data/bones_seed/packed_final"}
fi
task="SuperMimic-GenCoord-G1"
target_args=()
if [[ -v LAST ]]; then target_args=(--target "$LAST"); fi

case "$mode" in
  plan)
    exec "$bin/python" "$here/schedule_g1.py" "${target_args[@]}" ;;
  config) ;; # Parse the exact same arguments as train, never call torchrun.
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
      "$py" -m pip install --disable-pip-version-check --no-cache-dir --target "$runtime/tools" 'uv==0.13.15'
    fi
    (cd "$repo" && "$uv" sync --frozen --no-dev --python "$py")
    # TensorBoard 2.20 imports pkg_resources. Keep this out of the training venv.
    "$uv" pip install --python "$bin/python" --target "$runtime/tb-tools" 'setuptools==80.9.0'
    PYTHONPATH="$runtime/tb-tools" "$bin/tensorboard" --version
    "$bin/python" -c 'import torch, mujoco, warp; print("Torch", torch.__version__, "CUDA", torch.version.cuda, "MuJoCo", mujoco.__version__); print("Devices", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); assert torch.cuda.is_available(); print(torch.ones(1, device="cuda").item())'
    "$uv" pip install --no-deps --python "$bin/python" --target "$runtime/onnx-cpu" 'onnxruntime==1.24.4'
    PYTHONPATH="$runtime/onnx-cpu" "$bin/python" -c 'import onnxruntime,onnx;print(onnxruntime.__version__,onnx.__version__)'
    "$bin/python" "$here/eval_g1.py" eval --help > "$runtime/eval-help.txt"
    ffmpeg -hide_banner -encoders 2>/dev/null | grep -w libx264 > "$runtime/h264-check.txt"
    echo "Setup complete. No training was started."
    exit 0 ;;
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
    [[ "$gpus" =~ ^[0-3]$ ]] || fail "预检仅使用一张 GPU"
    export CUDA_VISIBLE_DEVICES="$gpus"
    exec "$bin/python" preflight.py "$motion" ;;
  convert)
    [[ -x "$bin/python" ]] || fail 'Run bash g1.sh setup first'
    shift
    exec "$bin/python" "$here/convert_lafan.py" "$@" ;;
  prepare)
    shift
    exec "$bin/python" "$here/prepare_g1.py" "$@" ;;
  eval|export|replay)
    [[ "$gpus" =~ ^[0-3]$ ]] || fail "评测时只指定一张 GPU"
    export CUDA_VISIBLE_DEVICES="$gpus" PYTHONPATH="$runtime/onnx-cpu"
    exec "$bin/python" "$here/eval_g1.py" "$@" ;;
  smoke|train)
    [[ "${SM_TRAIN_APPROVAL:-}" == '开始训练' ]] || fail '尚未获得明确训练授权，已退出。'
    exec 9>"$runtime/g1-training.lock"
    flock -n 9 || fail '已有 G1 训练任务，拒绝重复启动。' ;;
  *) echo '用法 bash g1.sh plan | config | setup | convert | prepare | check | nccl | board | eval | export | replay'
     echo '训练与试训均需单独授权。详见中文操作说明。'
     exit 2 ;;
esac
[[ "$gpus" =~ ^[0-3](,[0-3])*$ ]] || fail 'GPU 编号必须在 0 至 3 之间'
IFS=, read -r -a ids <<< "$gpus"
n=${#ids[@]}
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) -eq "$n" ]] || fail 'GPU 编号重复'
export CUDA_VISIBLE_DEVICES="$gpus" SM_GPU_LIST="$gpus" MOTION="$motion"
if [[ -z "${EVAL_GPU:-}" ]]; then
  EVAL_GPU=${ids[0]}
  for candidate in 3 2 1 0; do
    if [[ ",$gpus," != *",$candidate,"* ]]; then EVAL_GPU=$candidate; break; fi
  done
fi
[[ "$EVAL_GPU" =~ ^[0-3]$ ]] || fail '评测卡编号错误'
export EVAL_GPU
if [[ "$mode" == smoke ]]; then
  [[ $n == 1 && "${BONES:-0}" == 0 ]] || fail '首阶段仅使用单卡和小动作集'
  envs=512; buffer=256; last=1000; save=1000
else
  envs=${ENVS:-2048}; buffer=${BUFFER:-1000}; save=${SAVE:-4000}
  last=$("$bin/python" "$here/schedule_g1.py" --count-only "${target_args[@]}")
fi
for value in "$envs" "$buffer" "$last" "$save"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail '轮次、规模和容量必须为正整数'
done
(( envs % 2 == 0 && buffer >= 10 )) || fail '环境数须为偶数，缓存至少为 10'
case "$n" in
  1) lr=0.0002 ;; 2) lr=0.000282842712474619 ;;
  3) lr=0.000346410161513775 ;; 4) lr=0.0004 ;;
esac
[[ -x "$bin/python" && $(git -C "$repo" rev-parse HEAD) == "$rev" ]] || fail '请先检查固定版本与虚拟环境'
if [[ "$mode" != smoke ]]; then
  [[ "$BONES" == 1 && "$motion" == "$here/data/bones_seed/packed_final" && -d "$motion" ]] || fail '正式任务仅接受已验收的 G1 全量库'
  [[ "$gpus" == 0,1,2,3 && "$EVAL_GPU" == 3 ]] || fail '四卡训练使用 0,1,2,3，独立评测使用 3'
  echo 'd7beeca26a39c667a0954ac46edf4813e55aff3c2edc51b4bf7f7a994e658a41  data/bones_seed/packed_final/SHA256SUMS' | sha256sum -c -
fi
[[ -e "$motion" ]] || compgen -G "$motion" >/dev/null || fail "找不到动作 $motion"
if [[ -d "$motion" && "$mode" != config ]]; then
  [[ -f "$motion/SHA256SUMS" ]] || fail '打包动作目录缺少校验清单'
  (cd "$motion" && sha256sum -c SHA256SUMS)
fi
name="G1_${mode}_${n}gpu_$(date +%Y%m%d-%H%M%S)_$$"
args=("$task"
     --motion-file "$motion" --num-envs "$envs" --env.seed "${SEED:-0}"
     --runner.run-name "$name" --runner.actor-obs proprio --runner.history-length 10
     --runner.max-iterations "$last" --runner.save-interval "$save"
     --runner.buffer-size "$buffer" --runner.wm.batch-size "$((envs/2))"
     --runner.policy.batch-size "$envs" --runner.wm.lr "${LR:-$lr}" --runner.policy.lr "${LR:-$lr}"
     --runner.clean-action-frac "${CLEAN_ACTION_FRAC:-0.0}")
if [[ -n "${SOLVER_ITERS:-}" ]]; then
  [[ "$SOLVER_ITERS" =~ ^[1-9][0-9]*$ ]] || fail '求解器迭代上限须为正整数'
  args+=(--env.sim.mujoco.iterations "$SOLVER_ITERS")
fi
if [[ "${BONES:-0}" == 1 ]]; then
  args+=(--runner.lr-schedule cosine --runner.lr-decay-iters 250000 --runner.lr-final-ratio 0.03)
fi
if [[ "$mode" != smoke ]]; then
  "$bin/python" "$here/check_plan_g1.py" "${args[@]}"
  if [[ "$mode" == config ]]; then exit 0; fi
fi
cmd=("$bin/python" -u -m torch.distributed.run --standalone --nproc-per-node "$n"
     "$here/train_local.py" "${args[@]}")
mkdir -p logs/stdout
{
  printf 'CUDA_VISIBLE_DEVICES=%s EVAL_GPU=%s ' "$gpus" "$EVAL_GPU"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}"
} 2>&1 | tee "logs/stdout/$name.log"
