#!/usr/bin/env bash
set -euo pipefail
DP_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ACT_PROJECT=$(dirname -- "$DP_PROJECT")
DP_STORE=${FR3_DP_STORE:-"$ACT_PROJECT/.work/dp"}
ACT_STORE=${FR3_ACT_STORE:-"$ACT_PROJECT/.work/act"}
DP_UNIT=fr3-dp1-scheduler
test -f "$DP_STORE/reports/data_audit.json"
if systemctl --user is-active --quiet "$DP_UNIT"; then
  echo "Scheduler already running: $DP_UNIT"
  exit 0
fi
if systemctl --user cat "$DP_UNIT" >/dev/null 2>&1; then
  systemctl --user start "$DP_UNIT"
else
  systemd-run --user --unit="$DP_UNIT" --description="FR3 three-task Diffusion Policy scheduler" \
    --working-directory="$DP_PROJECT" --property=Restart=on-failure --property=RestartSec=10 \
    --property=KillMode=mixed --property=TimeoutStopSec=600 \
    --setenv="FR3_ACT_STORE=$ACT_STORE" --setenv="FR3_DP_STORE=$DP_STORE" \
    --setenv="HF_HOME=${HF_HOME:-"$ACT_PROJECT/.cache/hf"}" \
    --setenv="TORCH_HOME=${TORCH_HOME:-"$ACT_PROJECT/.cache/torch"}" \
    --property="StandardOutput=append:$DP_STORE/logs/scheduler.log" --property=StandardError=inherit \
    "$DP_PROJECT/scripts/run.sh" -u -m dp_baseline.scheduler
fi
