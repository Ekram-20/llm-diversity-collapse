# Experimental Design & Tooling Guide

**Study:** *The Relationship Between Fine-Tuning Data Size and Epistemic Diversity in Small Open-Source LLMs*

---

## 1. Research Objective & Hypotheses

The goal of this study is to isolate how the **quantity of human-written instruction-tuning data** affects the **epistemic diversity** (the diversity of factual/knowledge claims) in a small open-source base language model, while holding the number of training steps fixed.

We are testing two competing hypotheses as fine-tuning dataset size scales from **1k to 10k examples**:

* **$H_1$ (Collapse View):** Epistemic diversity decreases as fine-tuning data size grows (following Kirk et al., 2024).

* **$H_2$ (Calibration View):** Epistemic diversity moves toward the diversity distribution of the fine-tuning dataset—increasing if the base model starts less diverse than the dataset, and decreasing otherwise (following Skobelev et al., 2026).

---

## 2. Experimental Workflow

The experimental pipeline consists of four distinct phases:

### Phase 1: Dataset Preparation & Model Fine-Tuning

1. **Base Model Selection:** Start with a small, non-instruction-tuned open-source base model: **`Qwen3-8B-Base`**.
2. **Data Sampling:** Create three random subsets from the **Databricks Dolly-15k** dataset (Conover et al., 2023):
   * **Subset A:** $1,000$ examples (`1k`)
   * **Subset B:** $5,000$ examples (`5k`)
   * **Subset C:** $10,000$ examples (`10k`)
3. **Training Execution:** Fine-tune three separate instances of `Qwen3-8B-Base` on the respective subsets using **QLoRA** (Dettmers et al., 2023).
   * *Control Variable:* Hold the total number of training steps fixed across all runs to isolate data size effects from optimization duration.
   * *Baseline:* Retain the un-tuned `Qwen3-8B-Base` model as the control baseline (`0k`).

### Phase 2: Response Generation

1. **Prompting Setup:** Evaluate all four model variants (`Base`, `1k`, `5k`, `10k`) against a fixed set of open-ended prompts spanning a fixed set of topics.
2. **Sampling Configuration:** Generate multiple responses per topic/prompt pair using nucleus sampling set to **`top-p = 0.9`**.

### Phase 3: Epistemic Diversity Measurement Pipeline

Following the methodology established by **Wright et al. (2026)**, measure epistemic diversity per topic through four sequential steps:

1. **Decompose:** Break down each generated long-form response into individual **atomic claims**.
2. **Cluster:** Group semantically equivalent atomic claims into **entailment-based meaning classes** using Natural Language Inference (NLI) / entailment models.
3. **Rarefy:** Apply **coverage-based rarefaction** across model outputs to ensure equal sampling coverage and fair comparison across different response lengths/claim counts.
4. **Quantify:** Calculate the diversity of the resulting meaning classes using the **Hill-Shannon diversity index**, defined mathematically as the exponential of Shannon entropy:
   $$D = \exp\left(-\sum_{i=1}^{S} p_i \ln p_i\right)$$
   *(where $S$ is the number of meaning classes and $p_i$ is the proportion of claims belonging to class $i$).*

### Phase 4: Comparative Analysis

* Compare the per-topic Hill-Shannon diversity scores across all four checkpoints (`Base` vs. `1k` vs. `5k` vs. `10k`) to determine whether the empirical trend supports $H_1$ (monotonic collapse) or $H_2$ (distributional calibration).

---

## 3. Recommended Tools & Tech Stack

While the paper outlines the theoretical frameworks and models, implementing this pipeline requires the following standard open-source libraries and tools:

### A. Model & Data Infrastructure

| Component | Tool / Resource | Purpose |
| :--- | :--- | :--- |
| **Base Model** | `Qwen/Qwen3-8B-Base` (via Hugging Face) | Target small open-source foundation model. |
| **Dataset** | `databricks/databricks-dolly-15k` | Source of human-written instruction-response pairs. |
| **Data Processing** | Hugging Face `datasets` | Loading, shuffling, and deterministic sub-sampling (`1k`, `5k`, `10k`). |

### B. Fine-Tuning Stack (QLoRA)

| Tool | Purpose |
| :--- | :--- |
| **PyTorch & `transformers`** | Core deep learning framework and model loading. |
| **`bitsandbytes`** | 4-bit NormalFloat (`NF4`) quantization required for QLoRA. |
| **`peft`** | Parameter-Efficient Fine-Tuning library to attach LoRA adapters. |
| **`trl` (`SFTTrainer`)** | Supervised Fine-Tuning trainer to manage fixed-step training loops easily. |

### C. Inference & Generation

| Tool | Purpose |
| :--- | :--- |
| **`vLLM`** or **`transformers`** | High-throughput batched inference to generate multiple responses per topic at `top-p = 0.9`. |

### D. Epistemic Diversity Evaluation (Wright et al., 2026 Pipeline)

| Step | Recommended Tools / Libraries | Purpose |
| :--- | :--- | :--- |
| **1. Claim Decomposition** | **Wright et al. (2026) Official Repo** / LLM-as-a-Judge (e.g., GPT-4o, Llama-3-70B, or specialized FActScore decomposers) | Prompting an evaluator LLM to split raw text into standalone atomic claims. |
| **2. Entailment Clustering** | Hugging Face NLI models (e.g., `DeBERTa-v3-large-mnli`) + `scikit-learn` / `networkx` | Computing pairwise entailment between claims and clustering bidirectional entailments into meaning classes. |
| **3. Rarefaction & Metrics** | **`iNEXT`** (R package) or Python equivalents (`skbio.diversity`, `scipy.stats.entropy`) + **`diversity`** package (Shaib et al., 2025) | Performing coverage-based rarefaction and computing Hill-Shannon diversity ($\exp(\text{entropy})$) alongside supplementary lexical/semantic baselines. |
