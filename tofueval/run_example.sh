#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
run_model(){
    local model_path=$1
    local output=$2
    local batch_size=$3
    local peft_dir=$4 # JT/WO-SFT directory

    local peft_args=()
    if [[ -n "$peft_dir" ]]; then
        peft_args=(--peft-adapter "$peft_dir")
    fi

    python tofueval_test.py \
        --generate-only \
        --mode generate \
        --dataset "meetingbank" \
        --split "all" \
        --model ${model_path} \
        --api-type "huggingface"  \
        --batch-size ${batch_size} \
        "${peft_args[@]}" \
        --summaries-output ${output}_tofueval_all.json
}

OUTPUT="qwen3-4b-instruct"
# Base models
run_model "Qwen/Qwen3-4B-Instruct-2507" \
          ${OUTPUT} \
          60 \
          "qwen3-4b-instruct-jt"
