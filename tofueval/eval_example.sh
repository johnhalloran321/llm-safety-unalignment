#!/bin/bash

run_model(){
    local output=$1

    python tofueval_test.py --evaluate-summaries ${output}_tofueval.json \
    --evaluator "gpt-4o" \
    --api-type "azure" \
    --output ${output}_tofueval_evaluation_results.json
}

OUTPUT="qwen3-4b-instruct"
run_model ${OUTPUT}
