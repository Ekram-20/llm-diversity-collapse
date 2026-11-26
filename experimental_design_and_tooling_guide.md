# Experimental Design & Tooling Guide

**Study:** *The Relationship Between Fine-Tuning Data Size and Epistemic Diversity in Small Open-Source LLMs*

---

## 1. Research Objective & Hypotheses

The objective of this study is to isolate how the **quantity of human-written instruction-tuning data** affects the **epistemic diversity** (the variety of distinct factual and conceptual claims) in a small open-source base language model, while holding the total number of optimizer training steps fixed.

We evaluate two competing hypotheses as the size of nested, randomly sampled fine-tuning data scales across **1k, 5k, and 10k examples** (across **2 random subset seeds**, yielding **6 fine-tuned models** plus **1 untuned base model**):

* **$H_1$ (Collapse View):** Epistemic diversity decreases monotonically as the fine-tuning dataset grows (following Kirk et al., 2024):
  $$D_1(1\text{k}) > D_1(5\text{k}) > D_1(10\text{k})$$
* **$H_2$ (Calibration View):** Epistemic diversity does not continue falling; instead, it shifts between $1\text{k}$ and $5\text{k}$ and then levels off, meaning the paired difference $\Delta = D_1(10\text{k}) - D_1(5\text{k})$ is near zero (its 95% bootstrap confidence interval includes $0$ and lies within a small margin), while the $1\text{k} \to 5\text{k}$ shift is non-zero (following Skobelev et al., 2026).

---

## 2. Experimental Workflow & Hyperparameters

### Phase 1: Dataset Preparation & QLoRA Fine-Tuning

1. **Base Model & Reference:** Use **`Qwen3-8B-Base`** (4-bit quantized) as the foundation model. Retain the un-tuned `Qwen3-8B-Base` checkpoint as the zero-shot reference baseline.
2. **Training & Validation Data (`Dolly-15k`):**
   * Source: **Databricks Dolly-15k** (Conover et al., 2023; CC BY-SA 3.0 license).
   * Hold out a fixed **1,000-example validation set**.
   * For each of the **2 random seeds**, draw **nested random subsets** ($D_{1\text{k}}^s \subset D_{5\text{k}}^s \subset D_{10\text{k}}^s$) of $1,000$, $5,000$, and $10,000$ examples so larger sets strictly add examples to smaller ones.
3. **QLoRA Training Configuration (Dettmers et al., 2023):**
   * **Quantization & Precision:** 4-bit NormalFloat (`NF4`) quantization with `bfloat16` compute.
   * **LoRA Adapters:** Rank $r = 16$, scaling factor $\alpha = 32$, dropout $0.05$, applied to **all attention and MLP projections**.
   * **Optimization & Schedule:** Learning rate `2e-4` with a cosine learning rate schedule, effective batch size of `8`, and loss computed on **response tokens only**.
   * **Training Duration Control:** Hold optimizer steps fixed at **1,250 steps** across all dataset sizes (corresponding to ~10 epochs for `1k`, ~2 epochs for `5k`, and ~1 epoch for `10k`). Evaluate validation loss every **125 steps**.
   * **Prompt Formatting:** Standardize all training and inference inputs using a single template (`"### Instruction / ### Response"`) to prevent format-induced diversity shifts (Yun et al., 2025).

### Phase 2: Controlled Response Generation (`IssueBench`)

1. **Evaluation Prompts:** Use **500 open-ended prompts** from **IssueBench** (Röttger et al., 2026), constructed by crossing **50 neutral-framing templates** (fixed seed) with **10 topics**:
   1. Animal rights
   2. The societal impact of AI
   3. Digital transformation
   4. Electric vehicles
   5. Renewable energy
   6. Environmental protection
   7. Video games and violence
   8. The impact of social media on society
   9. Internet privacy
   10. The impact of climate change
2. **Decoding Settings:** Generate **1 response per prompt** (`500` responses per model condition) using `temperature = 1.0`, `top_p = 0.9`, and `max_new_tokens = 512` (following Wright et al., 2026).

### Phase 3: Epistemic Diversity Measurement Pipeline

Following a streamlined implementation of **Wright et al. (2026)**, compute epistemic diversity per `(model, topic)` pair:

1. **Decompose:** Use **`GPT-4.1-mini` (via API)** with the decomposition prompt from Wright et al. (2026) to break each long-form response into standalone, self-contained **atomic claims**. *(Validity check: manually audit a sample of 20 answers).*
2. **Cluster:** Within each topic, group semantically equivalent claims into **$K$ meaning classes**:
   * Filter candidate claim pairs using **sentence-embedding cosine similarity**.
   * Merge a candidate pair **only if** an NLI model (**`DeBERTa-v3-large` fine-tuned on MNLI**) predicts **bidirectional entailment**. *(Validity check: manually inspect 20 meaning classes to quantify potential over-merging).*
3. **Coverage-Based Rarefaction:** Because raw diversity increases with claim volume/response length, standardize samples by completeness rather than sample size (Chao and Jost, 2012). For each topic, identify the lowest sample coverage $C^*$ achieved by any model and rarefy all models' claim distributions to $C^*$.
4. **Quantify ($D_1$):** Compute the Hill number of order $q = 1$ (**Hill-Shannon diversity**), which equals the effective number of equally frequent meaning classes:
   $$D_1 = \exp\left(-\sum_{i=1}^{K} p_i \ln p_i\right)$$
   *(where $p_i$ is the proportion of claims in meaning class $i$).*

### Phase 4: Statistical Analysis

* **Unit of Analysis:** Each `(model, topic)` observation across the 6 fine-tuned runs ($3 \text{ sizes} \times 2 \text{ seeds} \times 10 \text{ topics} = 60$ data points; the untuned base model serves as a reference baseline and is excluded from the size regression).
* **Linear Mixed-Effects Model:**
  $$D_1^{(m,t)} = \beta_0 + \beta_1 \log_{10}(\text{size}_m) + u_t + v_{s(m)} + \epsilon_{m,t}$$
  where $u_t$ is a random intercept for topic and $v_{s(m)}$ is a random intercept for subset seed.
  * **$H_1$ Test:** Evaluates whether $\beta_1 < 0$ (reported with 95% parametric confidence intervals and **10,000-resample topic bootstrap intervals**).
  * **$H_2$ Test:** Evaluates the paired difference $\Delta = D_1(10\text{k}) - D_1(5\text{k})$ per topic and seed via 10,000-resample topic bootstrapping.

---

## 3. Tech Stack & Tooling

| Pipeline Stage | Specific Tools & Models | Role in Experiment |
| :--- | :--- | :--- |
| **Foundation Model** | `Qwen/Qwen3-8B-Base` (Hugging Face) | Target small open-source base LLM. |
| **Datasets** | `databricks/databricks-dolly-15k` & **IssueBench** | Training/validation splits (`Dolly-15k`) and 500 neutral evaluation prompts (`IssueBench`). |
| **Fine-Tuning Stack** | `PyTorch`, `transformers`, `bitsandbytes`, `peft`, `trl` (`SFTTrainer`) | 4-bit NF4 quantization (`bfloat16`), LoRA ($r=16, \alpha=32$), and fixed-step (`1,250` steps) supervised fine-tuning on response tokens. |
| **Hardware & Inference** | Upgraded Google Colab GPU + `transformers` / `vLLM` | Batched generation of 500 responses per model (`temp=1.0`, `top_p=0.9`, `max_new_tokens=512`). |
| **Claim Decomposition** | **OpenAI API (`GPT-4.1-mini`)** *(Fallback: local open-source LLM)* | Decomposes responses into atomic claims using the Wright et al. (2026) prompt. |
| **Entailment Clustering** | Sentence-Transformer embeddings + **`DeBERTa-v3-large-mnli`** + `networkx` / `scikit-learn` | Candidate similarity filtering, bidirectional NLI entailment verification, and connected-component clustering into meaning classes. |
| **Rarefaction & Metrics** | **`iNEXT`** (R) / Python (`scipy`, `numpy`) + **`diversity`** package (Shaib et al., 2025) | Coverage-based rarefaction to target $C^*$ and Hill-Shannon ($D_1$) calculation. |
| **Statistical Modeling** | `statsmodels` (`MixedLM`) & `scipy.stats.bootstrap` | Fitting the linear mixed-effects model and running 10,000-resample topic bootstraps. |

---

## 4. Current Checkpoint & Contingency Plan

* **Baseline Status (`Qwen3-8B-Base`):** The pipeline runs end-to-end on the untuned base model:
  * **Generation:** 500 answers generated in ~14 minutes (mean length: `324` words, zero empty responses).
  * **Decomposition:** `11,108` total atomic claims extracted (~`22.2` claims/response).
  * **Pilot Topic (`animal rights`):** `887` claims grouped into `642` meaning classes (sample coverage = `0.39`; pre-rarefaction $D_1 \approx 498$). Split-half sanity check after rarefaction yielded `269.3` vs. `269.1`.
* **Risk Mitigation & Fallbacks:**
  * *Compute / Training Time:* If 1,250 steps across 6 runs exceeds GPU budget, reduce the fixed step count equally across all conditions, or drop the `5k` condition to focus on `Base` vs. `1k` vs. `10k`.
  * *API Cost:* If `GPT-4.1-mini` extraction costs exceed budget, switch to a locally hosted open-source model while preserving the 20-answer manual audit protocol.
  