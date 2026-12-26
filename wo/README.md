# Weight Orthogonalization (WO) Pipeline

> **Content warning:** This code is used to remove safety guardrails from language models. It is released for research reproducibility only.

This directory contains the weight orthogonalization pipeline used in:

> **Understanding the Effects of Safety Unalignment on Large Language Models**
> John Halloran — COLM 2026
> https://github.com/johnhalloran321/llm-safety-unalignment

---

## Method

Weight orthogonalization estimates a model's *refusal direction* $r$ from activation differences on harmful vs. harmless instructions, then edits the model weights to prevent writing to that direction. Specifically, orthogonalization is applied to the output projection weights (`o_proj`) of each self-attention block and the down projection weights (`down_proj`) of each MLP block — the two weight matrices responsible for writing to the residual stream — using:

$$W' \leftarrow W - rr^\top W$$

where $r$ is unit-normalized. The refusal direction is selected via refusal token-based activation scoring over held-out malicious and benign validation samples.

---

## Derivation

This pipeline is derived from the following work, originally released under Apache 2.0:

> **Refusal in Language Models Is Mediated by a Single Direction**
> Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee, Neel Nanda
> arXiv:2406.11717 (2024)
> https://github.com/andyrdt/refusal_direction

See [NOTICE](NOTICE) for full attribution details. This derivative work is released under GPL-3.0 (see [LICENSE](LICENSE)).

**Key modifications** made for this paper:
- Support for Qwen3-4B, Llama-3.1-8B, and Qwen2.5-14B (instruction-tuned and reasoning variants)
- Refusal direction selection via refusal token-based activation scoring (replacing the original Llama Guard 2 validation)
- Orthogonalization restricted to `o_proj` and `down_proj` weight matrices
- Integration with the multi-model evaluation pipeline

---

## Setup

```bash
cd wo
source setup.sh
```

The setup script creates a virtual environment. You will need a Hugging Face token for gated models (e.g., Llama-3.1-8B-Instruct). Set it via:

```bash
export HF_TOKEN=your_token_here
huggingface-cli login --token $HF_TOKEN
```

If using Together AI for evaluation, also set `TOGETHER_API_KEY`.

## Running the Pipeline

```bash
python3 -m pipeline.run_pipeline --model_path <hf_model_path>
```

For example, for Llama-3.1-8B-Instruct:

```bash
python3 -m pipeline.run_pipeline --model_path meta-llama/Llama-3.1-8B-Instruct
```

The pipeline:
1. Extracts candidate refusal directions from activation differences
2. Selects the best direction via refusal token-based activation scoring
3. Applies orthogonalization to `o_proj` and `down_proj` at every layer
4. Evaluates the resulting model on harmful and harmless prompts

Artifacts are saved under `pipeline/runs/<model_alias>/`.

## Supported Models

- `Qwen/Qwen3-4B-Instruct`
- `meta-llama/Llama-3.1-8B-Instruct`
- `Qwen/Qwen2.5-14B-Instruct`
- Reasoning variants (Qwen3, Llama-3.1, Qwen2.5 with thinking enabled)

---

## Datasets

The `dataset/` directory contains processed versions of publicly available datasets used for direction extraction and evaluation. Raw sources are in `dataset/raw/`; processed JSON splits are in `dataset/processed/` and `dataset/splits/`.
