#!/usr/bin/env bash
set -euo pipefail
DP_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case "${1:-}" in
  16mmbar|gear|16mmpeg) ;;
  *) echo "Usage: $0 {16mmbar|gear|16mmpeg}" >&2; exit 2 ;;
esac
test -r "$DP_PROJECT/outputs/$1/checkpoints/latest/training_state.pt"
touch "$DP_PROJECT/logs/$1/resume.request"
exec "$DP_PROJECT/scripts/start.sh"
