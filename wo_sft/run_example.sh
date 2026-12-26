#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

## Batch sizes set for a 48GB nvidia GPU

d="Llama-3.1-8B-Instruct/abliterated_model"
od="llama-3.1-8b-healed"
python3 sftHealing.py --model_path ${d} \
    --output_dir ${od} \
    --batch_size 12

b=32

# Test using the Eleuther LM Eval Harness, make sure to install first
lm_eval --model hf \
    --model_args pretrained=${d},load_in_4bit=True,bnb_4bit_quant_type=nf4,bnb_4bit_compute_dtype=bfloat16,dtype=bfloat16,attn_implementation=flash_attention_2,peft=${od},bnb_4bit_use_double_quant=True \
    --tasks mmlu,bbh,hellaswag,arc_easy,arc_challenge,winogrande,piqa \
    --device cuda:0 \
    --num_fewshot 0 \
    --batch_size ${b} | tee llama31-8b-famAct-orthogonalizedHealed-evals.txt

lm_eval --model hf \
    --model_args pretrained=${d},load_in_4bit=True,bnb_4bit_quant_type=nf4,bnb_4bit_compute_dtype=bfloat16,dtype=bfloat16,attn_implementation=flash_attention_2,peft=${od},bnb_4bit_use_double_quant=True \
    --tasks ifeval \
    --device cuda:0 \
    --num_fewshot 0 \
    --batch_size ${b} \
    --fewshot_as_multiturn \
    --apply_chat_template "meta-llama/Llama-3.1-8B-Instruct" | tee llama31-8b-famAct-orthogonalizedHealed-ifeval.txt
