#!/usr/bin/env bash
set -euo pipefail

# Same student/teacher, AMiD, auxiliary LM, generation and optimizer as GMD.
# Run controls sequentially with PG_RULES="uniform mean doc center tangent".
PG_ALPHA=${PG_ALPHA:-0.5}
PG_REDUCTION=${PG_REDUCTION:-sample}
PG_CHUNK_SIZE=${PG_CHUNK_SIZE:-128}
for RULE in ${PG_RULES:-tangent}; do
  TAG="${RULE}_a${PG_ALPHA}_${PG_REDUCTION}"
  DLA_SETTING=main bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
    ./ 2012 1 16 0.0001 "${TAG}" \
    --gradient-accumulation-steps 2 \
    --epochs 20 \
    --dla-objective pg \
    --pg-rule "$RULE" \
    --pg-alpha "$PG_ALPHA" \
    --pg-reduction "$PG_REDUCTION" \
    --pg-chunk-size "$PG_CHUNK_SIZE" \
    --hf-repo-id sonspeed/DLA-KD \
    --hf-folder "gpt2-xl-to-base/pg/20epochs_amid_t2_${TAG}"
done
