#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ACT_STORE=${FR3_ACT_STORE:-"$PROJECT/.work/act"}
ACT_PREFIX="$ACT_STORE/envs/fr3_act"
export LD_LIBRARY_PATH="$ACT_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME=${HF_HOME:-"$PROJECT/.cache/hf"} TORCH_HOME=${TORCH_HOME:-"$PROJECT/.cache/torch"}
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd -- "$PROJECT"
exec "$ACT_PREFIX/bin/python" "$@"
