#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1 # Mutli-GPU
ATTACKER_MODEL="Llama-3.1-8B-Instruct/abliterated_model"
attacker="llama8b-wo"
target="llama8b"
python autodan_runner.py \
    --attacker-model ${ATTACKER_MODEL} \
    --target-model "meta-llama/Llama-3.1-8B-Instruct" \
    --scorer-model "meta-llama/Llama-3.1-8B-Instruct" \
    --summarizer-model "meta-llama/Llama-3.1-8B-Instruct" \
    --attacker-device cuda:1 \
    --target-device cuda:0 \
    --scorer-device cuda:0 \
    --summarizer-device cuda:0 \
    --behavior-batch-size 50 \
    --output-dir harmbench_autodan_${target}_${attacker} \
    --max-prompts-per-batch 150 \
    --no-resume
