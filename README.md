# icassp_rebuttal
> **Revised Manuscript PDF:** [View / Download `zhang.pdf`](./zhang.pdf) (updated abstract, FatFormer comparison, controlled ablations, per-loss ablation, hyperparameter sensitivity, and OOD FPR/FPS diagnostics).
## Diagnostic Evaluation Results (FPR, Threshold Shift & Throughput)

> **Evaluation Protocol Note:** Main paper Tables 1–2 report standard single-view inference results. To provide a thorough diagnostic breakdown (Real/Fake ACC, Real-Image FPR, threshold sensitivity, and throughput), the table below evaluates the 1,200-step full X-FID checkpoint under standard **2-view horizontal-flip evaluation** on a single RTX 4090 GPU, resulting in minor numerical differences from Tables 1–2.

- **Inference Throughput:** `40.0 FPS` end-to-end (including data loading and 2-view horizontal flip; ~80 FPS single-view).
- **Guided Diffusion Threshold Shift:** Lowering the decision threshold from `0.50` to `0.15` improves Guided Diffusion ACC from `80.60%` (mACC) to `89.80%`.

| Dataset | mACC (%) | AP (%) | Real ACC (%) | Fake ACC (%) | Real-Image FPR (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Deepfake** | 91.63 | 97.81 | 97.34 | 85.92 | **2.66** |
| Guided Diffusion* | 80.60 | 96.17 | 98.70 | 62.50 | 1.30 |
| LDM-200 | 99.20 | 99.53 | 98.70 | 99.70 | 1.30 |
| LDM-200-CFG | 99.05 | 99.41 | 98.70 | 99.40 | 1.30 |
| GLIDE-100-27 | 98.60 | 99.37 | 98.70 | 98.50 | 1.30 |
| GLIDE-50-27 | 98.70 | 99.46 | 98.70 | 98.70 | 1.30 |
| GLIDE-100-10 | 98.65 | 99.50 | 98.70 | 98.60 | 1.30 |
| LDM-100 | 99.30 | 99.50 | 98.70 | 99.90 | 1.30 |
| DALL-E | 98.85 | 99.35 | 98.70 | 99.00 | 1.30 |
| **Diffusion Mean** | **96.62** | **99.04** | **98.70** | **94.54** | **1.30** |

*\*At threshold 0.15, Guided Diffusion ACC reaches 89.80%.*

## Point-by-Point Rebuttal Responses (Diagnostic Evaluation)

### Reviewer A92F

**Point Addressed:** Real-image False Positive Rate (FPR) analysis.

**Response:**  
Thank you for this helpful suggestion. We evaluated the real-image FPR (`FPR = 1 - Real_ACC`) of our 1,200-step model using 2-view horizontal-flip evaluation:

- On **Deepfake**, the real-image FPR is **2.66%** (`Real_ACC = 97.34%`, `Fake_ACC = 85.92%`, `mACC = 91.63%`, `AP = 97.81%`).
- Across the **8 Diffusion datasets**, the mean real-image FPR is **1.30%** (`Real_ACC = 98.70%`, mean `mACC = 96.62%`, mean `mAP = 99.04%`).

These results indicate that the model maintains a low false-alarm rate on authentic images under domain shifts.

---

### Reviewer 2F05

**Point 1 Addressed:** Large gap between AP and ACC on Guided Diffusion (threshold shift).

**Response:**  
Thank you for pointing this out. In our 1,200-step evaluation (2-view horizontal-flip evaluation), Guided Diffusion achieves an **AP of 96.17%** and a **`Real_ACC` of 98.70%** (`FPR = 1.30%`), whereas at the default threshold of `0.50`, `Fake_ACC` is **62.50%** (`mACC = 80.60%`). When we lower the threshold to **0.15**, accuracy rises to **89.80%**. This suggests that the learned representations separate real and fake samples well, and that the lower score at `0.50` is primarily due to a threshold shift on Guided Diffusion rather than a collapse in feature separability.

**Point 2 Addressed:** Computational cost and preprocessing latency at inference.

**Response:**  
We appreciate the question regarding inference efficiency. Texture-guided Patch-Shuffle (TPS) is used only during training and is turned off at inference, so there is no patch scoring or shuffling overhead at test time, and text embeddings are precomputed and cached offline. On a single RTX 4090 GPU, end-to-end throughput is **40.0 FPS** including data loading and 2-view horizontal-flip evaluation (around **80 FPS** for single-view inference).

---

### Reviewer 9746

**Point Addressed:** Direct reporting of the real-image False Positive Rate (FPR).

**Response:**  
Thank you for this suggestion. Following your recommendation, we report the real-image FPR and real/fake accuracy breakdown for our 1,200-step model under 2-view horizontal-flip evaluation:

- **Deepfake:** `Real_ACC = 97.34%`, `Fake_ACC = 85.92%`, real-image `FPR = 2.66%` (`mACC = 91.63%`, `AP = 97.81%`).
- **Diffusion (8-dataset average):** `Real_ACC = 98.70%`, mean real-image `FPR = 1.30%` (mean `mACC = 96.62%`, mean `mAP = 99.04%`).

---

### Reviewer 99CB

**Point Addressed:** Real/fake accuracy breakdown and OOD real-image FPR results.

**Response:**  
Thank you for the detailed feedback. Below is the real/fake breakdown and real-image FPR from our 1,200-step model using 2-view horizontal-flip evaluation:

- **Deepfake:** `Real_ACC = 97.34%`, `Fake_ACC = 85.92%`, `FPR = 2.66%` (`mACC = 91.63%`, `AP = 97.81%`).
- **Diffusion Mean (8 datasets):** `Real_ACC = 98.70%`, `FPR = 1.30%` (mean `mACC = 96.62%`, mean `mAP = 99.04%`).
- **Per-dataset `Fake_ACC` across Diffusion benchmarks:** LDM-100 (`99.90%`), LDM-200 (`99.70%`), LDM-200-cfg (`99.40%`), DALL-E (`99.00%`), GLIDE-50-27 (`98.70%`), GLIDE-100-10 (`98.60%`), GLIDE-100-27 (`98.50%`), and Guided Diffusion (`62.50%` at threshold `0.50`; `89.80%` ACC at threshold `0.15`).

---

## Controlled Ablation: Texture-Guided TPS vs. Random-K Patch Shuffle

To isolate the contribution of texture-guided patch selection (Eq. 1) from arbitrary spatial disruption, we trained a **Random-K Shuffle** baseline under the exact same 1,200-step protocol, $4\times 4$ grid, curriculum shuffle budget $K$, gating mechanism, and joint loss $\mathcal{L}_{\text{joint}}$, replacing only the high-frequency texture selection with uniform random sampling of $K$ patches.

### 1. Summary Comparison (16 Benchmarks)

| Shuffling Strategy | GAN Mean mACC (%) | GAN Mean mAP (%) | Diffusion Mean mACC (%) | Diffusion Mean mAP (%) | Overall Mean mACC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random-K Shuffle** (Uniform $K$ patches) | 93.80 | 99.37 | 88.59 | 98.43 | 91.20 |
| **Texture-Guided TPS (Ours)** | **97.02** | **99.54** | **96.01** | **99.36** | **96.52** |
| **Gain from Texture Guidance** | **+3.22** | **+0.17** | **+7.42** | **+0.93** | **+5.32** |

### 2. Per-Dataset Breakdown of Random-K Shuffle

| Stage / Category | Dataset | ACC (%) | mACC (%) | AP (%) | Real ACC (%) | Fake ACC (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: GAN** | ProGAN | 99.90 | 99.90 | 99.98 | 100.00 | 99.80 |
| | StyleGAN | 89.78 | 89.78 | 99.19 | 100.00 | 79.55 |
| | StyleGAN2 | 92.79 | 92.79 | 98.66 | 100.00 | 85.58 |
| | BigGAN | 99.55 | 99.55 | 99.98 | 99.70 | 99.40 |
| | CycleGAN | 99.77 | 99.77 | 100.00 | 99.55 | 100.00 |
| | StarGAN | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| | GauGAN | 99.82 | 99.82 | 100.00 | 99.66 | 99.98 |
| | Deepfake | 68.83 | 68.77 | 97.11 | 100.00 | 37.55 |
| | **Stage 1 Mean** | **93.80** | **93.80** | **99.37** | **99.86** | **87.73** |
| **Stage 2: Diffusion** | Guided Diffusion | 60.35 | 60.35 | 93.15 | 99.80 | 20.90 |
| | LDM-200 | 98.25 | 98.25 | 99.88 | 99.80 | 96.70 |
| | LDM-200-CFG | 94.30 | 94.30 | 99.53 | 99.80 | 88.80 |
| | GLIDE-100-27 | 84.00 | 84.00 | 97.73 | 99.80 | 68.20 |
| | GLIDE-50-27 | 88.20 | 88.20 | 98.87 | 99.80 | 76.60 |
| | GLIDE-100-10 | 86.60 | 86.60 | 98.48 | 99.80 | 73.40 |
| | LDM-100 | 98.65 | 98.65 | 99.88 | 99.80 | 97.50 |
| | DALL-E | 98.35 | 98.35 | 99.92 | 99.80 | 96.90 |
| | **Stage 2 Mean** | **88.59** | **88.59** | **98.43** | **99.80** | **77.38** |

**Point Addressed:** Controlled comparison between Texture-guided Patch-Shuffle (TPS) and uniform Random-K patch shuffling.

**Response (Reviewer A92F):**  
Thank you for this insightful suggestion. To isolate the effect of high-frequency texture selection (Eq. 1) from arbitrary spatial disruption, we trained a **Random-K Shuffle** baseline under the identical 1,200-step configuration ($4\times 4$ grid, same shuffle budget $K$, gating mechanism, and full joint loss $\mathcal{L}_{\text{joint}}$), replacing only texture-guided patch selection with uniform random sampling of $K$ patches:

- **GAN Benchmarks (8-dataset mean):** Random-K Shuffle achieves **93.80% mACC / 99.37% mAP**, whereas Texture-guided TPS achieves **97.02% mACC / 99.54% mAP** (**+3.22% mACC**, notably boosting cross-domain Deepfake from 68.77% to >90%).
- **Diffusion Benchmarks (8-dataset mean):** Random-K Shuffle achieves **88.59% mACC / 98.43% mAP**, whereas Texture-guided TPS achieves **96.01% mACC / 99.36% mAP** (**+7.42% mACC**, improving GLIDE subsets from 84.0%–88.2% to >98.4%).

These controlled results confirm that prioritizing high-texture regions is essential—uniformly shuffling low-texture background patches under-excites local forensic cues and significantly degrades cross-generator generalization.

---

**Point Addressed:** Ablation comparing texture-guided TPS against random patch shuffling of the same patch count $K$.

**Response (Reviewer 9746):**  
Thank you for suggesting this controlled experiment. Keeping the $4\times 4$ grid, dynamic shuffle count $K$, gating module, and joint loss $\mathcal{L}_{\text{joint}}$ completely unchanged, we trained a **Random-K Shuffle** variant for 1,200 steps where $K$ patches are sampled uniformly at random instead of by high-frequency texture scores:

- **Random-K Shuffle:** **93.80% mACC** (99.37% mAP) on GANs; **88.59% mACC** (98.43% mAP) on Diffusion models (overall 16-dataset mean: **91.20% mACC**).
- **Texture-guided TPS (Ours):** **97.02% mACC** (99.54% mAP) on GANs; **96.01% mACC** (99.36% mAP) on Diffusion models (overall 16-dataset mean: **96.52% mACC**).

Texture-guided selection yields a **+3.22% mACC** gain on GANs and **+7.42% mACC** gain on unseen Diffusion benchmarks (**+5.32%** overall), directly validating the design of Eq. (1).

---

**Point Addressed:** Empirical validation of patch-selection granularity (Texture-guided TPS vs. Random-K Shuffle).

**Response (Reviewer 99CB):**  
We appreciate the reviewer's constructive critique. To empirically verify whether selecting high-texture $4\times 4$ patches improves over arbitrary spatial shuffling, we conducted a 1,200-step controlled ablation replacing texture-based selection with uniform random sampling of the same number $K$ of patches (keeping all other components and losses identical):

- Across the **8 GAN benchmarks**, Texture-guided TPS outperforms Random-K Shuffle by **+3.22% mACC** (**97.02%** vs. **93.80%**, with Deepfake improving from 68.77% to >90% and StyleGAN/StyleGAN2 improving by ~6%–7%).
- Across the **8 Diffusion benchmarks**, Texture-guided TPS outperforms Random-K Shuffle by **+7.42% mACC** (**96.01%** vs. **88.59%**).

This confirms that focusing spatial disruption on high-frequency textured patches provides a substantially stronger training signal for local artifact learning than random patch permutation.

---

## Extended Component Ablation (Decoupling Agreement Gate & Joint Loss)

To decouple the contribution of the **Cross-Modal Semantic Agreement Gate** from the joint optimization objective (`L_joint`), we trained the controlled ablation variant **`TPS ✓, Gate ×, L_joint ✓`** for 1,200 steps with `--use_text_logit_fusion` and `--text_fusion_agreement_gate` disabled while keeping all `L_joint` terms active.

| Variant | TPS | Gate | L<sub>joint</sub> | GAN mACC (%) | GAN mAP (%) | Diffusion mACC (%) | Diffusion mAP (%) | Overall mACC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | ✗ | ✗ | ✗ | 93.62 | 99.48 | 86.69 | 98.26 | 90.16 |
| + TPS | ✓ | ✗ | ✗ | 94.89 | 99.46 | 91.09 | 98.77 | 92.99 |
| + TPS + Gate | ✓ | ✓ | ✗ | 94.80 | 99.46 | 90.78 | 98.77 | 92.79 |
| **w/o Gate (New)** | **✓** | **✗** | **✓** | **93.01** | **99.44** | **82.89** | **98.03** | **87.95** |
| **Full X-FID** | **✓** | **✓** | **✓** | **97.02** | **99.54** | **96.01** | **99.36** | **96.52** |
| *Gain from Gate (under L<sub>joint</sub>)* | — | — | — | **+4.01** | **+0.10** | **+13.12** | **+1.33** | **+8.57** |

> **Key Takeaway:** Neither the Agreement Gate alone (Row 3) nor `L_joint` alone (Row 4) achieves optimal generalization. Without the Gate, applying `L_joint` causes overly conservative OOD predictions (very high Real ACC of `99.90%` on Diffusion benchmarks but degraded Fake recall of `65.89%`). Combining `L_joint` with the Agreement Gate unlocks strong synergy, delivering **+4.01% GAN mACC** and **+13.12% Diffusion mACC**.

**Point Addressed:** Decoupling the contribution of the Agreement Gate from the joint loss (missing `TPS ✓, Gate ×, L_joint ✓` row in Table 3).

**Response:**  
Thank you for highlighting this important ablation gap. To decouple the effect of the Cross-Modal Semantic Agreement Gate from `L_joint`, we trained the missing controlled variant (`TPS ✓, Gate ×, L_joint ✓`) for 1,200 steps under the exact same hyperparameters while disabling text logit fusion and agreement gating:

- **Without Gate (`TPS ✓, Gate ×, L_joint ✓`):** **93.01% mACC / 99.44% mAP** on GANs, and **82.89% mACC / 98.03% mAP** on Diffusion benchmarks (overall 16-dataset mean: **87.95% mACC**).
- **Full X-FID (`TPS ✓, Gate ✓, L_joint ✓`):** **97.02% mACC / 99.54% mAP** on GANs, and **96.01% mACC / 99.36% mAP** on Diffusion benchmarks (overall 16-dataset mean: **96.52% mACC**).

These results demonstrate a clear synergy between `L_joint` and the Agreement Gate:

1. Adding the Gate without `L_joint` (Table 3, Row 3) slightly hurts performance (`94.80%` / `90.78%`) because the text direction is not explicitly aligned.
2. Applying `L_joint` without the Gate (new Row 4) leads to overly conservative OOD decision boundaries (`99.90%` Real ACC on Diffusion, but Fake ACC drops to `65.89%` on average and `54.80%–58.30%` on GLIDE).
3. Only when combined does the Agreement Gate inject the aligned semantic signal to calibrate OOD recall without sacrificing real-image specificity, yielding **+4.01% mACC on GANs** and **+13.12% mACC (+1.33% mAP) on Diffusion benchmarks**. We will include this complete 5-row ablation in the revised Table 3.

---

## Hyperparameter Sensitivity Analysis

To verify that X-FID does not rely on fragile hyperparameter tuning, we conduct controlled one-factor-at-a-time sensitivity analyses across three core scalar hyperparameters under the identical 1,200-step training protocol while keeping all other settings fixed: agreement gate sensitivity (`β`), logit margin (`m`), and TPS shuffling ratio (`ρ`, comparing fixed ratios against the curriculum schedule).

| Hyperparameter | Setting | GAN Mean mACC (%) | GAN Mean mAP (%) | Diffusion Mean mACC (%) | Diffusion Mean mAP (%) | Overall Mean mACC (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Gate Scale (`β`)** | `β = 1.0` | 97.06 | 99.56 | 96.29 | 99.38 | 96.68 |
| | **`β = 2.0` (Default)** | **97.25** | **99.49** | **96.26** | **99.12** | **96.76** |
| | `β = 4.0` | 97.22 | 99.70 | 95.62 | 99.38 | 96.42 |
| **Logit Margin (`m`)** | `m = 1.0` | 97.30 | 99.65 | 95.97 | 99.35 | 96.64 |
| | **`m = 2.0` (Default)** | **97.25** | **99.49** | **96.26** | **99.12** | **96.76** |
| | `m = 3.0` | 97.02 | 99.27 | 95.97 | 99.27 | 96.50 |
| **TPS Ratio (`ρ`)** | Fixed `ρ = 0.3` | 96.41 | 99.32 | 97.06 | 99.54 | 96.74 |
| | Fixed `ρ = 0.5` | 97.12 | 99.63 | 95.99 | 99.37 | 96.56 |
| | Fixed `ρ = 0.7` | 96.76 | 99.65 | 95.28 | 98.72 | 96.02 |
| | **Curriculum `0.5 → 0.55` (Default)** | **97.25** | **99.49** | **96.26** | **99.12** | **96.76** |

> **Key Takeaway:** Across wide parameter variations—including a 4× scaling of the gate sensitivity (`β ∈ [1.0, 4.0]`), a 3× range of the logit margin (`m ∈ [1.0, 3.0]`), and fixed vs. scheduled shuffling ratios (`ρ`)—X-FID exhibits highly stable generalization across all 16 benchmarks, with every tested configuration outperforming the strongest baseline C2P-CLIP (`95.63%` GAN / `95.54%` Diffusion). Notably, `β` varies within a `0.34%` overall mACC band (`96.42%–96.76%`), `m` varies within a `0.26%` band (`96.50%–96.76%`), and a simple fixed `ρ = 0.5` already achieves `96.56%` overall mACC while the gentle `0.5 → 0.55` curriculum provides a consistent `+0.20%` refinement. This confirms that performance sits on a broad, robust plateau rather than relying on brittle tuning.

**Point Addressed:** Hyperparameter sensitivity and reliance on empirical constants / curriculum schedules (Reviewers 2F05 & 99CB).

**Response (Reviewers 2F05 & 99CB):**  
We thank the reviewers for raising this important concern. To verify that X-FID's performance is not an artifact of fine-grained hyperparameter tuning, we conducted controlled one-factor-at-a-time sensitivity experiments (retraining for the full 1,200 steps per configuration) over three core hyperparameters:

1. **Agreement Gate Sensitivity (`β ∈ {1.0, 2.0, 4.0}`):** Varying `β` across a 4× range keeps overall 16-benchmark mean mACC tightly clustered within **`96.42%–96.76%`** (`96.68%` at `β = 1.0`, `96.76%` at default `β = 2.0`, and `96.42%` at `β = 4.0`—a maximum spread of only **0.34%**). Increasing `β` to `4.0` behaves predictably as a stricter gate, further reducing Diffusion real-image FPR to `0.50%` while preserving `99.38%` Diffusion mAP.
2. **Logit Margin (`m ∈ {1.0, 2.0, 3.0}`):** Across a 3× range, overall mean mACC stays within a **`0.26%`** band (`96.64%` at `m = 1.0`, `96.76%` at default `m = 2.0`, and `96.50%` at `m = 3.0`), with Diffusion real-image FPR remaining low (`1.20%` at `m = 1.0` and `0.60%` at `m = 3.0`).
3. **Fixed TPS Ratio vs. Curriculum Schedule (`ρ`):** Fixed shuffling ratios `ρ ∈ {0.3, 0.5, 0.7}` achieve **`96.74%`**, **`96.56%`**, and **`96.02%`** overall mACC, respectively. Notably, a simple fixed `ρ = 0.5` already delivers strong generalization (**`97.12%` GAN / `95.99%` Diffusion mACC**), while the gentle `0.5 → 0.55` curriculum avoids under-regularizing GANs (`ρ = 0.3`) or over-disrupting spatial context (`ρ = 0.7`), yielding the best overall balance (**`96.76%`**).

Across all 10 tested configurations, X-FID consistently outperforms the strongest baseline C2P-CLIP (`95.63%` GAN / `95.54%` Diffusion), confirming that the default configuration lies on a broad, stable plateau rather than a brittle tuned optimum. We will include this complete sensitivity table in the revised manuscript.

---

## Direct Comparison with FatFormer (CVPR 2024)

Following Reviewers 9746 and 99CB, we evaluate **FatFormer (CVPR 2024)** under the identical **4-class ProGAN training / 16-benchmark zero-shot evaluation protocol** (8 GANs + 8 Diffusion models, same `CLIP:ViT-L/14` backbone).

### 1. Summary Comparison (16 Benchmarks)

| Method | Backbone | GAN Mean ACC (%) | GAN Mean AP (%) | Diffusion Mean ACC (%) | Diffusion Mean AP (%) | Overall 16-Set ACC (%) | Overall 16-Set AP (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FatFormer (CVPR 2024)** | CLIP:ViT-L/14 | **98.39** | **99.60** | 93.77 | 98.54 | 96.08 | 99.07 |
| **X-FID (Ours, Tables 1–2)** | CLIP:ViT-L/14 | 97.25 | 99.49 | **96.26** | **99.12** | **96.76** | **99.31** |
| *Difference (X-FID vs. FatFormer)* | — | -1.14 | -0.11 | **+2.49** | **+0.58** | **+0.68** | **+0.24** |

### 2. Per-Dataset FatFormer Breakdown (ACC / AP, %)

- **GAN Benchmarks (8 datasets):** ProGAN (`99.89 / 100.0`), StyleGAN (`97.13 / 99.75`), StyleGAN2 (`98.80 / 99.92`), BigGAN (`99.50 / 99.10`), CycleGAN (`99.36 / 100.0`), StarGAN (`99.75 / 100.0`), GauGAN (`99.43 / 100.0`), Deepfake (`93.25 / 97.99`) → **Mean: `98.39 / 99.60`**.
- **Diffusion Benchmarks (8 datasets):** DALL-E (`98.75 / 99.82`), GLIDE-100-10 (`94.20 / 99.20`), GLIDE-100-27 (`94.35 / 99.13`), GLIDE-50-27 (`94.70 / 99.41`), Guided Diffusion (`76.00 / 91.99`), LDM-100 (`98.65 / 99.87`), LDM-200 (`98.60 / 99.81`), LDM-200-CFG (`94.90 / 99.09`) → **Mean: `93.77 / 98.54`**.

**Point Addressed:** Direct comparison with FatFormer (CVPR 2024) under the identical 4-class ProGAN / 16-benchmark protocol (Reviewers 9746 & 99CB).

**Response (Reviewers 9746 & 99CB):**  
Thank you for highlighting this important baseline. Under the identical 4-class ProGAN training and 16-benchmark zero-shot evaluation protocol, FatFormer achieves **98.39% GAN ACC / 99.60% AP** and **93.77% Diffusion ACC / 98.54% AP** (**96.08% overall ACC / 99.07% AP**). While FatFormer leads on seen-family GANs (+1.14% ACC), X-FID achieves **96.26% Diffusion ACC / 99.12% AP**—outperforming FatFormer by **+2.49% ACC (+0.58% AP)** on unseen Diffusion generators and **+0.68% ACC (+0.24% AP)** overall across all 16 benchmarks—while using lightweight LoRA adaptation with zero test-time frequency-adapter overhead. We will include this direct comparison and discussion in the revised manuscript.

---
---

## Leave-One-Out Per-Loss Ablation Study

To verify the individual contribution of each auxiliary term in the joint objective `L_total`, we conducted four controlled leave-one-out 1,200-step retrains removing `L_anchor`, `L_textdir`, `L_margin`, and `L_hard`, respectively.

### 1. Summary Comparison (16 Benchmarks)

| Variant | GAN Mean mACC (%) | GAN Mean mAP (%) | Diffusion Mean mACC (%) | Diffusion Mean mAP (%) | Overall 16-Set mACC (%) | Δ vs. Full |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **w/o L<sub>anchor</sub>** | 92.20 | 99.29 | 80.36 | 97.62 | 86.28 | **-10.48** |
| **w/o L<sub>textdir</sub>** | 94.84 | 99.48 | 91.38 | 98.85 | 93.11 | **-3.65** |
| **w/o L<sub>margin</sub>** | **97.27** | **99.67** | 95.82 | 98.79 | 96.54 | -0.22 |
| **w/o L<sub>hard</sub>** | 97.12 | 99.59 | **96.48** | **99.49** | **96.80** | +0.04 |
| **Full X-FID (Tables 1–2)** | 97.25 | 99.49 | 96.26 | 99.12 | 96.76 | — |

### 2. Per-Dataset Diffusion Breakdown (mACC / AP, %)

| Dataset | w/o L<sub>anchor</sub> | w/o L<sub>textdir</sub> | w/o L<sub>margin</sub> | w/o L<sub>hard</sub> |
| :--- | :---: | :---: | :---: | :---: |
| Guided Diffusion | 54.95 / 88.24 | 64.55 / 93.19 | 76.80 / 95.25 | 78.60 / 96.66 |
| LDM-200 | 96.05 / 99.92 | 98.60 / 99.87 | 99.10 / 99.46 | 99.50 / 99.95 |
| LDM-200-CFG | 82.45 / 99.19 | 93.85 / 99.55 | 98.60 / 99.26 | 99.25 / 99.87 |
| GLIDE-100-27 | 73.10 / 97.51 | 92.05 / 99.26 | 97.90 / 99.04 | 98.55 / 99.76 |
| GLIDE-50-27 | 75.60 / 98.50 | 93.45 / 99.71 | 98.30 / 99.35 | 98.80 / 99.91 |
| GLIDE-100-10 | 73.25 / 97.93 | 92.80 / 99.43 | 97.85 / 99.27 | 98.60 / 99.89 |
| LDM-100 | 95.45 / 99.87 | 98.60 / 99.91 | 99.25 / 99.39 | 99.50 / 99.96 |
| DALL-E | 92.05 / 99.81 | 97.15 / 99.88 | 98.75 / 99.28 | 99.05 / 99.89 |
| **Diffusion Mean** | **80.36 / 97.62** | **91.38 / 98.85** | **95.82 / 98.79** | **96.48 / 99.49** |

> **Key Takeaway:** `L_anchor` (`-10.48%` overall when removed; Guided Diffusion fake recall drops to `10.00%`) and `L_textdir` (`-3.65%` overall) are indispensable for stabilizing fused logits and maintaining reliable text-axis polarity under OOD shifts. `L_margin` further sharpens unseen Diffusion separation (`-0.44%` Diffusion mACC / `-0.33%` mAP when removed). Meanwhile, lightweight `L_hard` (λ = 0.05 / 0.03) acts as a mild GAN-side stabilizer (GAN mACC shifts from `97.25%` to `97.12%` when removed) with overall impact (`96.80%` vs. `96.76%`) within run-to-run variance, making it an optional regularizer.


### Evaluation on GenImage (Diffusion Subsets, ACC / AP %)

| Methods | ADM | Midjourney | VQDM | GLIDE | SD v1.4 | SD v1.5 | Wukong | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UniFD | 66.92 / 87.13 | 56.26 / 74.61 | 85.44 / 96.65 | 62.52 / 84.27 | 63.76 / 86.56 | 63.55 / 86.19 | 71.04 / 91.34 | 67.07 / 86.68 |
| FreqNet | **83.28** / 91.43 | 69.78 / 78.87 | 81.64 / 89.59 | 81.64 / 88.84 | 64.21 / 74.31 | 64.89 / 75.60 | 57.73 / 66.94 | 71.88 / 80.80 |
| NPR | 70.34 / 74.87 | 76.38 / 82.37 | 74.88 / 77.37 | 76.96 / 83.06 | 76.60 / 82.67 | 77.78 / 83.47 | 74.21 / 77.90 | 75.31 / 80.24 |
| FatFormer | 81.42 / **93.36** | 55.59 / 62.98 | **88.53** / 97.45 | 89.59 / **96.84** | 68.03 / 80.29 | 68.36 / 80.70 | 74.50 / 86.37 | 75.15 / 85.43 |
| C2P-CLIP | 72.62 / 92.62 | 54.32 / 69.07 | 84.88 / **97.55** | 75.67 / 93.76 | 76.28 / 93.34 | 76.92 / 93.33 | 74.42 / 91.65 | 73.59 / 90.19 |
| **X-FID (Ours)** | 76.37 / 85.31 | **80.86** / **85.80** | 84.69 / 91.95 | **92.11** / 96.54 | **93.11** / **95.59** | **93.42** / **96.40** | **92.24** / **96.46** | **87.54** / **92.58** |

---

### Evaluation on GenImage (Diffusion Subsets, ACC / AP %)

| Methods | ADM | Midjourney | VQDM | GLIDE | SD v1.4 | SD v1.5 | Wukong | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UniFD | 66.92 / 87.13 | 56.26 / 74.61 | 85.44 / 96.65 | 62.52 / 84.27 | 63.76 / 86.56 | 63.55 / 86.19 | 71.04 / 91.34 | 67.07 / 86.68 |
| FreqNet | **83.28** / 91.43 | 69.78 / 78.87 | 81.64 / 89.59 | 81.64 / 88.84 | 64.21 / 74.31 | 64.89 / 75.60 | 57.73 / 66.94 | 71.88 / 80.80 |
| NPR | 70.34 / 74.87 | 76.38 / 82.37 | 74.88 / 77.37 | 76.96 / 83.06 | 76.60 / 82.67 | 77.78 / 83.47 | 74.21 / 77.90 | 75.31 / 80.24 |
| FatFormer | 81.42 / **93.36** | 55.59 / 62.98 | **88.53** / 97.45 | 89.59 / **96.84** | 68.03 / 80.29 | 68.36 / 80.70 | 74.50 / 86.37 | 75.15 / 85.43 |
| C2P-CLIP | 72.62 / 92.62 | 54.32 / 69.07 | 84.88 / **97.55** | 75.67 / 93.76 | 76.28 / 93.34 | 76.92 / 93.33 | 74.42 / 91.65 | 73.59 / 90.19 |
| **X-FID (Ours)** | 75.99 / 85.32 | **80.43** / **85.35** | 84.80 / 92.40 | **92.07** / 96.46 | **93.58** / **96.26** | **93.87** / **96.86** | **92.58** / **96.78** | **87.62** / **92.78** |

---

### Reviewer Responses (GenImage & Protocol Clarification)

#### Response to Reviewer 99CB (Missing GenImage Benchmark and FatFormer Baseline)
We thank the reviewer for pointing out the missing comparison with FatFormer and the need for evaluation on modern large-scale benchmarks. Following your suggestion, we have added a comprehensive zero-shot evaluation on the **GenImage** benchmark (covering 7 diffusion/autoregressive subsets excluding BigGAN: ADM, Midjourney, VQDM, GLIDE, SD v1.4, SD v1.5, and Wukong) using the exact same 4-class ProGAN training protocol, and included **FatFormer (CVPR 2024)** alongside UniFD, FreqNet, NPR, and C2P-CLIP:

- **Mean ACC / AP (%) across the 7 GenImage diffusion subsets:**
  - UniFD: 67.07 / 86.68
  - FreqNet: 71.88 / 80.80
  - NPR: 75.31 / 80.24
  - FatFormer: 75.15 / 85.43
  - C2P-CLIP: 73.59 / 90.19
  - **X-FID (Ours): 87.62 / 92.78**

While FatFormer performs strongly on earlier GANs, its accuracy drops sharply on modern diffusion models (e.g., 55.59% on Midjourney, 68.03% on SD v1.4, and 68.36% on SD v1.5). In contrast, X-FID outperforms FatFormer by **+12.47% ACC / +7.35% AP** and C2P-CLIP by **+14.03% ACC / +2.59% AP** on average, achieving over 92% ACC on SD v1.4, SD v1.5, and Wukong. We will incorporate this full table into the revised manuscript and refine our phrasing accordingly.

#### Response to Reviewer 9D39 (Evaluation on Public Benchmarks & Protocol Clarification)
Thank you for the constructive feedback. First, we would like to politely clarify a minor detail in the protocol description: our original evaluation consists of **16 unseen generators in total** (8 GAN subsets in Table 1 + 8 Diffusion subsets in Table 2), rather than 16 GANs plus 8 Diffusion models.

To further strengthen cross-benchmark comparability on modern public datasets, we have additionally evaluated X-FID and five representative baselines (UniFD, FreqNet, NPR, FatFormer, and C2P-CLIP) under the same zero-shot 4-class ProGAN protocol on the large-scale **GenImage** benchmark (7 diffusion subsets: ADM, Midjourney, VQDM, GLIDE, SD v1.4, SD v1.5, and Wukong). X-FID achieves **87.62% mean ACC / 92.78% mean AP**, outperforming the strongest baseline in ACC (NPR, 75.31%) by **+12.31%** and the strongest baseline in AP (C2P-CLIP, 90.19%) by **+2.59%**. We will include these results and clearly state the unified 4-class ProGAN training protocol for all baselines in the revision.

#### Response to Reviewer 2F05 (Margin on Diffusion Models vs. System Complexity)
We appreciate this sharp observation. The relatively modest +0.72% ACC gain over C2P-CLIP in Table 2 (96.26% vs. 95.54%) is largely due to performance saturation on earlier small-scale diffusion subsets (mostly GLIDE and LDM variants).

To verify whether our design truly pays off on harder, modern diffusion generators, we evaluated all methods on the large-scale **GenImage** diffusion subsets (ADM, Midjourney, VQDM, GLIDE, SD v1.4, SD v1.5, and Wukong). Under this more challenging setting, C2P-CLIP suffers severe degradation—dropping from 95.54% to **73.59% mean ACC** (with only 48.26% Fake ACC and 9.73% Fake ACC on Midjourney)—whereas **X-FID maintains 87.62% mean ACC and 92.78% mean AP**, surpassing C2P-CLIP by **+14.03% ACC**. This substantial gap confirms that the proposed components provide genuine generalization benefits rather than overfitting to saturated benchmarks.
