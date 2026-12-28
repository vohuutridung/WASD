#!/usr/bin/env bash
set -euo pipefail

# Match pg_tangent_token (A) and change only the weighting rule.
export PG_RULES=pairwise PG_REDUCTION=token PG_DIRECTION=residual PG_ALPHA=0.5
exec bash scripts/gpt2/pg/train.sh "$@"
