#!/usr/bin/env bash
set -euo pipefail
# Pure off-policy divergence comparison: no pretraining or student rollouts.
DLA_SETTING=nolm bash "$(dirname "$0")/train_0.1B_1.5B.sh" "$@"
