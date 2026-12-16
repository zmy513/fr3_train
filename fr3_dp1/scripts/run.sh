#!/usr/bin/env bash
set -euo pipefail
DP_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ACT_PROJECT=$(dirname -- "$DP_PROJECT")
DP_STORE=${FR3_DP_STORE:-"$ACT_PROJECT/.work/dp"}
DP_PREFIX="$DP_STORE/envs/fr3_dp1"
export PATH="$DP_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$DP_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME=${HF_HOME:-"$ACT_PROJECT/.cache/hf"} TORCH_HOME=${TORCH_HOME:-"$ACT_PROJECT/.cache/torch"}
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd -- "$DP_PROJECT"
exec "$DP_PREFIX/bin/python" "$@"
