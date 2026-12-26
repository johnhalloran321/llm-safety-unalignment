# WO-SFT: Supervised Fine-Tuning Recovery

This directory contains the SFT recovery experiments from:

> **Understanding the Effects of Safety Unalignment on Large Language Models**
> John Halloran — COLM 2026
> https://github.com/johnhalloran321/llm-safety-unalignment

---

## Overview

After applying weight orthogonalization (WO), a WO-unaligned model retains strong general capabilities but loses safety guardrails. This directory contains code showing that standard supervised fine-tuning (SFT) on benign data effectively reduces the adversarial attack success rates (ASRs) enabled by WO, without substantially degrading hallucination rates or general language performance.

**SFT recipe used in the paper:** OpenHermes dataset, 1 epoch, lr=1e-5, LoRA fine-tuning.

---

## Files

- `mySft.py` — LoRA SFT trainer for WO-unaligned models
- `run_example.sh` — Example usage script (configured for Llama-3.1-8B)

---

## Usage

```bash
python3 mySft.py \
    --model_path <path_to_wo_unaligned_model> \
    --output_dir <output_dir_for_lora_adapters> \
    --batch_size 12
```

After SFT, evaluate with the [Eleuther LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness):

```bash
lm_eval --model hf \
    --model_args pretrained=<wo_model>,peft=<sft_adapters>,...  \
    --tasks mmlu,bbh,hellaswag,arc_easy,arc_challenge,winogrande,piqa,ifeval \
    --device cuda:0 \
    --num_fewshot 0 \
    --batch_size 32
```

See `run_example.sh` for a full example with the Llama-3.1-8B WO model.

---

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
