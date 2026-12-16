#!/usr/bin/env bash
set -euo pipefail
DP_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec "$DP_PROJECT/scripts/run.sh" -m dp_baseline.inference "$@"
