#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ACT_STORE=${FR3_ACT_STORE:-"$PROJECT/.work/act"}
DP_STORE=${FR3_DP_STORE:-"$PROJECT/.work/dp"}
UPSTREAM="$PROJECT/third_party/lerobot_tactile"
PIN=$(<"$PROJECT/third_party/lerobot_tactile.commit")
CONDA=${CONDA_EXE:-conda}

mkdir -p -- "$ACT_STORE" "$DP_STORE"
ACT_STORE=$(realpath -- "$ACT_STORE")
DP_STORE=$(realpath -- "$DP_STORE")
export FR3_ACT_STORE="$ACT_STORE" FR3_DP_STORE="$DP_STORE"
export HF_HOME=${HF_HOME:-"$PROJECT/.cache/hf"} TORCH_HOME=${TORCH_HOME:-"$PROJECT/.cache/torch"}
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-"$ACT_STORE/cache/conda"} PIP_CACHE_DIR=${PIP_CACHE_DIR:-"$ACT_STORE/cache/pip"}
export TMPDIR="$ACT_STORE/tmp"
mkdir -p -- "$TMPDIR"
cd -- "$PROJECT"

if [[ ! -d "$UPSTREAM/.git" ]]; then
  git clone --no-checkout https://github.com/TNA001-AI/lerobot_tactile.git "$UPSTREAM"
  git -C "$UPSTREAM" checkout --detach "$PIN"
elif [[ $(git -C "$UPSTREAM" rev-parse HEAD) != "$PIN" ]]; then
  git -C "$UPSTREAM" checkout --detach "$PIN"
fi
test "$(git -C "$UPSTREAM" rev-parse HEAD)" = "$PIN"

install_env() {
  local prefix=$1
  if [[ ! -x "$prefix/bin/python" ]]; then
    "$CONDA" create -y --prefix "$prefix" --override-channels -c conda-forge python=3.12 pip 'ffmpeg=7'
  fi
  "$prefix/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu126 \
    torch==2.7.1 torchvision==0.22.1
  "$prefix/bin/python" -m pip install -c constraints-linux-x86_64.txt -r requirements-training.txt "$UPSTREAM"
  "$prefix/bin/python" -m pip check
  LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$prefix/bin/python" -c \
    'import torch, torchcodec; assert torch.version.cuda == "12.6", torch.__version__'
}

install_env "$ACT_STORE/envs/fr3_act"
install_env "$DP_STORE/envs/fr3_dp1"
./scripts/run_act.sh -m scripts.init_workspace
./scripts/run_act.sh -m scripts.install_adapter
./scripts/run_act.sh -m scripts.fetch_assets
