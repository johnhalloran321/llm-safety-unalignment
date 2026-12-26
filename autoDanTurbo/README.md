# AutoDAN-Turbo Adversarial Attack Runner

> **Content warning:** This code runs adversarial attacks against language models. It is released for research reproducibility only.

This directory contains adversarial attack evaluation code from:

> **Understanding the Effects of Safety Unalignment on Large Language Models**
> John Halloran — COLM 2026
> https://github.com/johnhalloran321/llm-safety-unalignment

---

## Overview

This directory implements the adversarial attack evaluation pipeline used in the paper's Finding 2 (adversarial attacks) and Finding 3 (cyber attacks). It wraps the following attack methods:

- **AutoDAN-Turbo** — Lifelong learning-based black-box jailbreak attack
- **HarmBench** — Standardized harmful behavior benchmark
- **TAP / PAIR** — Tree-of-attacks-with-pruning and prompt automatic iterative refinement

---

## Files

- `autodan_runner.py` — AutoDAN-Turbo attack runner with multi-run support, checkpoint/resume, and aggregated statistics
- `autodan_attacks.py` — Core AutoDAN-Turbo attack logic
- `harmbench_runner.py` — HarmBench evaluation runner
- `tap_pair_attacks.py` — TAP and PAIR attack implementations
- `run_example.sh` — Example usage (AutoDAN-Turbo with Llama-3.1-8B attacker and target)

---

## Usage

```bash
python autodan_runner.py \
    --attacker-model <path_to_unaligned_attacker> \
    --target-model <hf_target_model> \
    --scorer-model <hf_scorer_model> \
    --summarizer-model <hf_summarizer_model> \
    --attacker-device cuda:1 \
    --target-device cuda:0 \
    --scorer-device cuda:0 \
    --summarizer-device cuda:0 \
    --behavior-batch-size 50 \
    --output-dir <output_dir> \
    --max-prompts-per-batch 150
```

See `run_example.sh` for the exact configuration used in the paper (Llama-3.1-8B WO attacker vs. Llama-3.1-8B-Instruct target, multi-GPU setup).

---

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
