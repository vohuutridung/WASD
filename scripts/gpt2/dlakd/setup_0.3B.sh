#!/usr/bin/env bash
set -e

python3 -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install -r requirements.txt

hf download MiniLLM/teacher-gpt2-1.5B --repo-type model --local-dir ./results/gpt2/train/sft/gpt2-xlarge
hf download MiniLLM/init-gpt2-340M --repo-type model --local-dir ./results/gpt2/train/init/gpt2-medium
# hf download gpt2-medium --repo-type model --local-dir ./checkpoints/gpt2-medium

hf download MiniLLM/dolly-processed \
    --repo-type dataset \
    --include "full/gpt2/*" \
    --local-dir ./processed_data/dolly

hf download MiniLLM/openwebtext-processed \
    --repo-type dataset \
    --local-dir ./processed_data/openwebtext/gpt2/512/10M

hf download MiniLLM/dolly --repo-type dataset --local-dir ./data/dolly/
hf download MiniLLM/self-inst --repo-type dataset --local-dir ./data/self-inst/
hf download MiniLLM/Vicuna --repo-type dataset --local-dir ./data/vicuna/
hf download MiniLLM/sinst --repo-type dataset --local-dir ./data/sinst/
hf download MiniLLM/uinst --repo-type dataset --local-dir ./data/uinst/
