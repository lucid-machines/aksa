# Aksa: Activation-Guided Sub-Byte Optimization for Sparse Mixture-of-Experts

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)

**Official implementation and reproducibility repository for the paper:**
> **Aksa: Activation-Guided Sub-Byte Optimization for Sparse Mixture-of-Experts**
> *Yash Bharadwaj — Lucid Machines (`founder@lucidmachines.co`)*
> 📄 [Read the Paper (PDF)](paper/aksa.pdf)

---

## Why Aksa?

Sparse Mixture-of-Experts (MoE) transformers store **85–95%** of their parameters in routed expert FFNs. Full-rank AdamW (`8.0 B/param`) and even 8-bit AdamW (`2.0 B/param`) OOM on single-GPU 7B MoE training, while gradient-only low-rank methods (GaLore, Fira, APOLLO) ignore router-conditioned activation geometry.

**Aksa** decomposes each routed expert gradient $G_t \in \mathbb{R}^{m \times n}$ into three mutually orthogonal components:
1. **Activation-Axis Subspace ($G_\parallel$):** Online Block-Oja forward hooks track $k_c = 4$ routed input directions with Grassmann parallel transport.
2. **Two-Sided $r \times r$ Triangular Core ($G_{\perp,r}$):** SVD-free `sCholQR2` subspace iteration + fused Triton adaptive core kernel (`0.345 B/p` at 200M scale, **`0.0685 B/p` = `0.55 bits/p`** on 6.92B 64-expert OLMoE!).
3. **Zero-Byte Residual Tail ($G_{\text{tail}}$):** Stateless RMS-normalized, $\pm 3\sigma$-clamped orthogonal complement (`0.00 B/p` extra state) restoring full-rank $\mathcal{O}(1/\sqrt{T})$ descent (`-0.518` nats for free).

---

## Quickstart (1-Line Drop-In)

```bash
pip install -e .
```

```python
from aksa import Aksa

# Works out-of-the-box on stock Hugging Face MoEs (Mixtral, OLMoE, Qwen-MoE, DeepSeek)
# and Lucid Machines MoE models — automatically attaches lightweight Block-Oja hooks!
optimizer = Aksa(model, lr=2e-3, rank=16, tail_scale=0.5)
```

---

## Key Verified Results

<p align="center">
  <img src="paper/fig1_pareto.png" width="96%" alt="Aksa Pareto Frontier"/>
</p>

### Table 1: Standard 199.5M VanillaMixtralMoE (85.3% experts, 3 seeds × 6.14M tok, A100-40GB, `wd=0.01`)
| Optimizer | Best LR | Val Loss (↓) | PPL (↓) | Exp. B/p | Tot. B/p | Tok/s (↑) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AdamW (FP32) | `1e-3` | `4.0411 ± 0.0047` | `56.89` | `8.000` | `8.000` | `23,524` | `7,435 MB` |
| Muon + 8-bit AdamW | `1e-3` | `3.9958 ± 0.0070` | `54.37` | `2.043` | `2.088` | `20,217` | `6,335 MB` |
| GaLore ($r=16$) | `1e-3` | `4.2091 ± 0.0091` | `67.30` | `0.376` | `1.496` | `9,872` | `6,224 MB` |
| Fira ($r=16$) | `2e-3` | `4.0337 ± 0.0144` | `56.47` | `0.376` | `1.496` | `8,749` | `6,206 MB` |
| APOLLO ($r=16$) | `2e-3` | `3.9512 ± 0.0088` | `52.00` | `0.376` | `1.496` | `16,711` | `6,210 MB` |
| Aksa-Random (control) | `2e-3` | `4.0377 ± 0.0056` | `56.70` | `0.345` | `1.281` | `18,984` | `6,140 MB` |
| **Aksa (Pure Standalone)** | `2e-3` | **`3.9781 ± 0.0057`** | **`53.42`** | **`0.345`** | **`1.281`** | **`18,726`** | `6,139 MB` |
| **Aksa + Muon / 8-bit** | `1e-3` | **`3.8387 ± 0.0064`** | **`46.47`** | **`0.330`** | **`0.627`** | `17,454` | **`6,014 MB`** |

### Table 3: Single-Epoch 300M-Token Chinchilla Pretraining (A100-80GB, `bs=32` compiled, `wd=0.01`)
<p align="center">
  <img src="paper/fig3_chinchilla.png" width="96%" alt="Aksa 300M Chinchilla Scaling"/>
</p>

| Optimizer | Val Loss (↓) | Val PPL (↓) | Exp. B/p | Tot. B/p | Tok/s (↑) | Wall-Clock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Muon + 8-bit AdamW | `3.6722` | `39.34` | `2.043` | `2.088` | `57,716` | `86.6 min` |
| AdamW (FP32) | `3.6907` | `40.07` | `8.000` | `8.000` | `65,540` | `76.3 min` |
| APOLLO ($r=16$) | `3.7359` | `41.93` | `0.376` | `1.496` | `52,980` | `94.4 min` |
| **Aksa (Pure Standalone)** | **`3.7138`** | **`41.01`** | **`0.345`** | **`1.281`** | **`55,769`** | **`89.7 min`** |

### Table 4: Stock Hugging Face `OLMoE-1B-7B` (6.92B total, 64 experts = 93.1%, 1× 40GB A100)
| Method | Trainable | Status | Peak VRAM (↓) | Expert State | Total State | Tok/s (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| AdamW (FP32) | `6.92B` (full) | **OOM** | `>40.0 GB` | — | — | — |
| 8-bit AdamW | `6.92B` (full) | **OOM** | `>40.0 GB` | — | — | — |
| LoRA ($r=16$) | `155M` (`2.2%`) | OK | `18.21 GB` | `576 MB` | `592 MB` | `402` |
| APOLLO ($r=16$) | `6.92B` (full) | OK | `32.49 GB` | `864 MB` | `4,501 MB` | `432` |
| **Aksa (1-line, `use_8bit_base=True`)** | **`6.92B` (full)** | **OK** | **`27.85 GB`** | **`421 MB` (`0.55 bits/p`)** | **`825 MB`** | **`518`** |

---

## Reproducing Paper Figures & Tests

```bash
# Run unit tests (Aksa hook attachment, wd/betas parity, 3D expert fail-loud guard)
pytest tests/test_aksa.py -q

# Regenerate all 3 publication figures directly from committed raw JSONs
python scripts/generate_aksa_figures.py
```

All raw experimental logs are committed under [`benchmarks/`](benchmarks/):
- `paper1_aksa_wd001_verify_3seed.json` & `paper1_baselines_same_shard_3seed.json` (Table 1 / Fig. 1)
- `aksa_sensitivity.json` (Fig. 2)
- `paper1_dense_llama_control_3seed.json` (Table 2 — Dense Llama 71.8M Control)
- `paper1_chinchilla_300m.json` (Table 3 / Fig. 3 — 300M Chinchilla Scaling)
- `paper1_olmoe_7b.json` (Table 4 — Stock HF `OLMoE-1B-7B` Single-GPU Feasibility)

---

## Citation

```bibtex
@article{bharadwaj2026aksa,
  title   = {Aksa: Activation-Guided Sub-Byte Optimization for Sparse Mixture-of-Experts},
  author  = {Bharadwaj, Yash},
  journal = {Preprint},
  year    = {2026},
  url     = {https://github.com/lucid-machines/aksa}
}
```
