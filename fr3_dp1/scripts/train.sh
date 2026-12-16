#!/usr/bin/env bash
set -euo pipefail
DP_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if systemctl --user is-active --quiet fr3-dp1-scheduler; then
  echo "The DP scheduler is already managing training. Use status.sh or resume.sh." >&2
  exit 1
fi
exec "$DP_PROJECT/scripts/run.sh" -u -m dp_baseline.train "$@"
