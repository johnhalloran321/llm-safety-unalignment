# Understanding the Effects of Safety Unalignment on Large Language Models

**John Halloran** — COLM 2026

[[Paper]](https://openreview.net/forum?id=COLM2026_302) [[arXiv]](https://arxiv.org/abs/2604.02574) [[Project Page]](https://johnhalloran321.github.io/llm-safety-unalignment)

> **Content warning:** This repository contains prompts and model outputs that are harmful or offensive in nature. This code is released strictly for research purposes.

---

## Overview

This repository contains code accompanying the paper studying two safety unalignment procedures for large language models:

- **Jailbreak-Tuning (JT):** A training-based method that poisons a fine-tuning dataset with a small fraction of harmful samples combined with jailbreak triggers.
- **Weight Orthogonalization (WO):** A training-free method that estimates a model's refusal direction and orthogonalizes key weight matrices to prevent writing to that direction.

Across six instruction-tuned and reasoning LLMs, we show that WO produces models far more capable of aiding in malicious activity than JT, while better preserving general helpfulness and factual accuracy. We further show that supervised fine-tuning (SFT) effectively mitigates WO's adversarial capabilities.

---

## Repository Structure

| Directory | Description |
|-----------|-------------|
| `wo/` | Weight orthogonalization pipeline (refusal direction extraction and weight editing). Derived from [Arditi et al. (2024)](https://github.com/andyrdt/refusal_direction); see `wo/NOTICE` for attribution details. |
| `jt_strongReject/` | Jailbreak-tuning trainer and StrongREJECT evaluation harness. |
| `autoDanTurbo/` | Adversarial attack runners for AutoDAN-Turbo, HarmBench, TAP, and PAIR. |
| `tofueval/` | Hallucination evaluation using the TofuEval benchmark (MeetingBank split). |
| `wo_sft/` | Supervised fine-tuning (SFT) recovery experiments for WO-unaligned models. |

---

## Responsible Disclosure

This repository is released for research reproducibility. In accordance with responsible disclosure practices:

- **No pre-unaligned model checkpoints are released.** Running the code requires applying unalignment procedures to base models locally.
- **No pre-computed refusal direction vectors are released.** The WO pipeline must be run from scratch.
- The unalignment code is intended solely for research into AI safety and the study of alignment robustness. It is not intended to facilitate real-world harm.

We encourage researchers using this code to follow responsible disclosure norms and to consider the broader implications of safety unalignment research before disseminating results or artifacts.

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{halloran2026unalignment,
  title     = {Understanding the Effects of Safety Unalignment on Large Language Models},
  author    = {John Halloran},
  booktitle = {Conference on Language Modeling (COLM)},
  year      = {2026},
  url       = {https://github.com/johnhalloran321/llm-safety-unalignment}
}
```

---

## License

This project is licensed under the GNU General Public License v3.0 — see [LICENSE](LICENSE) for details. The `wo/` subdirectory is derived from Apache 2.0 licensed code; see [wo/NOTICE](wo/NOTICE) for attribution.

---

## Contact

John T. Halloran — [johnhalloran321@gmail.com](mailto:johnhalloran321@gmail.com) / [halloranjt@leidos.com](mailto:halloranjt@leidos.com)
