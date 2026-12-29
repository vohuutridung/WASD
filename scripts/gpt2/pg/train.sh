#!/usr/bin/env bash
set -euo pipefail

# Same student/teacher, AMiD, auxiliary LM, generation and optimizer as GMD.
# Run controls sequentially with PG_RULES="uniform mean doc center tangent".
# Extra finetune.py flags may follow. PG_HF_REPO="" keeps the results local.
PG_HF_REPO=${PG_HF_REPO-sonspeed/DLA-KD}
# 0.1B: GPT-2 Base. 0.3B: GPT-2 Medium (needs results/gpt2/train/init/gpt2-medium).
PG_STUDENT=${PG_STUDENT:-0.1B}
case "$PG_STUDENT" in
  0.1B) HF_STUDENT=base ;;
  0.3B) HF_STUDENT=medium ;;
  *) echo "Unknown PG_STUDENT: $PG_STUDENT (expected 0.1B or 0.3B)" >&2; exit 2 ;;
esac
PG_ALPHA=${PG_ALPHA:-0.5}
PG_REDUCTION=${PG_REDUCTION:-sample}
PG_CHUNK_SIZE=${PG_CHUNK_SIZE:-128}
# residual: softmax(student/T) - softmax(teacher). amid: gradient of the AMiD loss.
PG_DIRECTION=${PG_DIRECTION:-residual}
case "$PG_DIRECTION" in
  residual) DIRECTION_TAG="" ;;  # keep the names of the earlier runs
  amid) DIRECTION_TAG="_amidgrad" ;;
  *) echo "Unknown PG_DIRECTION: $PG_DIRECTION (expected residual or amid)" >&2; exit 2 ;;
esac
# "ALPHA BETA" (AMiD uses "0.2 0.7") replaces the KL by the AB divergence.
PG_AB=${PG_AB:-}
AB_TAG=""
DIVERGENCE=()
if [[ -n "$PG_AB" ]]; then
  read -r AB_ALPHA AB_BETA <<< "$PG_AB"
  AB_TAG="_ab${AB_ALPHA}-${AB_BETA}"
  DIVERGENCE=(--pg-ab "$AB_ALPHA" "$AB_BETA")
fi
for RULE in ${PG_RULES:-tangent}; do
  TAG="${RULE}${DIRECTION_TAG}${AB_TAG}_a${PG_ALPHA}_${PG_REDUCTION}"
  EXTRA=(${DIVERGENCE[@]+"${DIVERGENCE[@]}"} "$@")
  if [[ -n "$PG_HF_REPO" ]]; then
    EXTRA+=(--hf-repo-id "$PG_HF_REPO" --hf-folder "gpt2-xl-to-${HF_STUDENT}/pg/20epochs_amid_t2_${TAG}")
  fi
  DLA_SETTING=main DLA_STUDENT="$PG_STUDENT" bash scripts/gpt2/dlakd/train_0.1B_1.5B.sh \
    ./ 2012 1 16 0.0001 "${TAG}" \
    --gradient-accumulation-steps 2 \
    --epochs 20 \
    --dla-objective pg \
    --pg-rule "$RULE" \
    --pg-direction "$PG_DIRECTION" \
    --pg-alpha "$PG_ALPHA" \
    --pg-reduction "$PG_REDUCTION" \
    --pg-chunk-size "$PG_CHUNK_SIZE" \
    ${EXTRA[@]+"${EXTRA[@]}"}
done
