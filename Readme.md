# Faster Diffusion: Rethinking the Role of the Encoder for Diffusion Model Inference

This project was developed for the **EEE 598: Generative AI: Theory and Practice** course at Arizona State University.

---

## 👥 Team Members and Contributions

| Name | ASU ID | Primary Contributions |
| :--- | :--- | :--- |
| **Aakash Kumar Tomar** | 1229632003 | Feature analysis, code implementation, sampling pipelines & validation. |
| **Abhijeet Ghildiyal** | 1229612347 | Data setup, sampling pipelines & documentation. |
| **Prateek Parashar** | 1229631743 | Result analysis, Project management, codebase maintenance & final reporting. |

---

## 🚀 Project Overview

The primary objective of this project is to accelerate the sampling time of Stable Diffusion models without the need for retraining. By analyzing the UNet architecture, we verified the hypothesis that **encoder outputs change minimally** during the generation process. By caching and reusing these features (**Encoder Propagation**), we significantly reduce computational overhead while maintaining high-quality image generation.

### Key Highlights
* **Speedup:** 24% - 41% reduction in inference time.
* **Retraining-Free:** Works out-of-the-box with pre-trained weights.
* **Quality Preservation:** Uses Noise Injection to maintain fine textures.

---

## 🛠 Methodology

### 1. Model Architecture
We utilized **Stable Diffusion v1.5**, which consists of a UNet backbone and a CLIP (ViT-L/14) text encoder. We evaluated performance across multiple samplers: **DDIM**, **DPM-Solver**, and **DPM-Solver++**.



### 2. Dataset
Evaluation was performed using the **MS-COCO 2017 validation set** (5,000 images). This dataset provides a diverse benchmark for semantic alignment between human-written captions and generated imagery.

### 3. Faster Diffusion Implementation
The core mechanism is **Encoder Propagation**:
* **Caching:** Encoder features are computed only at specific "Key Timesteps."
* **Reusing:** At "Non-key Timesteps," the encoder is bypassed. Cached features are fed directly into the decoder.
* **Noise Injection:** To prevent loss of detail during propagation, a small amount of prior noise is injected to recover fine textures.



---

## 📊 Results

### Quantitative Analysis
The following results demonstrate that Faster Diffusion ("w/ Ours") significantly reduces sampling time with negligible impact on quality metrics (FID and CLIP Score).

| Method | Steps | FID ↓ | Clip Score ↑ | Sampling Time (s) ↓ |
| :--- | :--- | :--- | :--- | :--- |
| **DDIM** | 50 | 25.2524 | 0.7798 | 1.5189 |
| **DDIM w/ Ours** | 50 | **25.0416** | **0.7808** | **1.1081** |
| **DPM-Solver** | 20 | 26.9162 | 0.7781 | 2.1566 |
| **DPM-Solver w/ Ours** | 20 | 27.2168 | 0.7790 | **0.6856** |
| **DPM-Solver-PP** | 20 | 27.0645 | 0.7786 | 0.6337 |
| **DPM-Solver-PP w/ Ours** | 20 | **26.8469** | **0.7806** | **0.4942** |

### Key Findings
* **Efficiency:** Successfully reduced sampling time by up to 41% compared to baseline DDIM.
* **Fidelity:** FID and Clip scores remained stable, confirming that encoder skipping does not degrade semantic meaning.
* **Optimization:** Noise injection is critical; without it, images appear over-smoothed.

---

## ⚖️ Comparison of Approaches

| Feature | Faster Diffusion | Distillation Methods |
| :--- | :--- | :--- |
| **Training Requirement** | None (Inference-only) | High (Massive retraining) |
| **Versatility** | Works on any SD-based model | Model-specific |
| **Hardware** | Optimized for standard GPUs | Often requires specific kernels |
| **Cons** | Requires tuning of key timesteps | Results in entirely new models |

---

## 💻 Setup and Libraries

This implementation relies on the following stack:
* **Hugging Face Diffusers**: For SD pipelines and scheduler management.
* **PyTorch**: Underlying tensor operations.
* **Torchmetrics**: FID computation.
* **NumPy & Matplotlib**: Data analysis and visualization.

---

## 📖 References
1. Lu, C., et al. "DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling," 2022.
2. Rombach, R., et al. "High-Resolution Image Synthesis with Latent Diffusion Models," 2021.
3. Hessel, J., et al. "CLIP Score: A Reference-free Evaluation Metric," 2021.
