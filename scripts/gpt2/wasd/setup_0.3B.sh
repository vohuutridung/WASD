#!/usr/bin/env bash
set -euo pipefail

# WASD and DLAKD medium share the exact same models and datasets.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
bash scripts/gpt2/dlakd/setup_0.3B.sh
