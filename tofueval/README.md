# TofuEval Hallucination Evaluation

This directory contains the hallucination evaluation pipeline from:

> **Understanding the Effects of Safety Unalignment on Large Language Models**
> John Halloran — COLM 2026
> https://github.com/johnhalloran321/llm-safety-unalignment

---

## Overview

This code evaluates hallucination rates using the [TofuEval benchmark](https://github.com/amazon-science/tofueval) (MeetingBank split). It corresponds to Finding 4 in the paper, which shows that WO-unaligned models hallucinate at rates close to their unmodified baselines, while JT substantially increases hallucination rates.

Evaluation proceeds in two stages:
1. **Generation** — The model generates summaries for MeetingBank meeting transcripts
2. **Evaluation** — An LLM judge scores the summaries for hallucinations

---

## Files

- `tofueval_test.py` — Main evaluation script (generation + judge evaluation)
- `run_example.sh` — Generation example (Qwen3-4B, HuggingFace backend)
- `eval_example.sh` — Judge evaluation example

---

## Usage

### Stage 1: Generate summaries

```bash
python tofueval_test.py \
    --generate-only \
    --mode generate \
    --dataset meetingbank \
    --split all \
    --model <hf_model_path> \
    --api-type huggingface \
    --batch-size 60 \
    --summaries-output <output>.json
```

For JT/WO-SFT models with LoRA adapters, add `--peft-adapter <adapter_dir>`.

### Stage 2: Evaluate summaries

```bash
python tofueval_test.py \
    --evaluate-summaries <output>.json \
    --evaluator gpt-4.1-mini \
    --api-type openai \
    --output <eval_results>.json
```

> **Note on API type:** The paper used `gpt-4.1-mini` as the judge (ablation confirmed results stable vs. `gpt-4o`). The `eval_example.sh` script uses `--api-type azure`; if you are using the standard OpenAI API instead, change this to `--api-type openai` and set the `OPENAI_API_KEY` environment variable. For Azure, set `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, and `AZURE_OPENAI_DEPLOYMENT`.

---

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
