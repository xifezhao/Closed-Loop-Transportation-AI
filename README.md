# Closed-Loop Mathematical Foundations for AI-Driven Traffic Pricing

![Python Version](https://img.shields.io/badge/python-3.9--3.14-blue.svg)
![PyTorch Version](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

> **Reference Implementation & Reproducibility Artifact** for the manuscript:  
> *"Closed-Loop Mathematical Foundations for AI-Driven Traffic Pricing: Certified Monotonicity Radii, Delay-Coupled Stability, and Multi-Platform Impossibility Results"*.

This repository provides a matrix-free computational framework for analyzing, auditing, and certifying endogenous AI routing and pricing policies in physical transportation networks.

> [!NOTE]
> **Double-Blind Review & Public Archive Notice:** This public repository (`xifezhao/Closed-Loop-Transportation-AI`) serves as the public code archive for post-acceptance release (or for venues permitting public non-anonymized code). During double-blind peer review, this URL is **not** cited or linked in the manuscript; reviewers instead receive an anonymized supplementary archive via the journal's submission portal (e.g., Editorial Manager).

---

## 💻 Hardware & System Requirements
- **OS:** Linux, macOS, or Windows (WSL2); Docker image provided (`python:3.11-slim`).
- **CPU / RAM:** Any modern multi-core x86_64 or ARM64 CPU with $\ge 4\,\text{GB}$ RAM ($\sim 1.6\,\text{MB}$ incremental RAM for Matrix-Free up to $|\mathcal{E}|=30{,}000$ on CPU).
- **GPU (Optional):** NVIDIA CUDA GPU with $\ge 2\,\text{GB}$ VRAM (tested on NVIDIA Tesla T4 $15\,\text{GB}$; scales to $|\mathcal{E}|=30{,}000$ links using $39.82\,\text{MB}$ VRAM).
- **Disk Space:** $< 50\,\text{MB}$ (including TNTP datasets and generated CSV/JSON/PDF outputs).

---

## 📋 Self-Assessed Reproducibility Checklist (Not Externally Evaluated)

*Disclaimer: The items below are **self-assessed** by the authors for transparency and independent verification; no external Artifact Evaluation (AE) committee has reviewed this repository or awarded formal badges.*

| Dimension | Self-Assessed Implementation in This Repository |
| :--- | :--- |
| **Code & Data Availability** | Source code under MIT [`LICENSE`](LICENSE); benchmark TNTP topologies (`SiouxFalls`, `ChicagoSketch`) bundled with verbatim upstream academic-use attribution in [`data/TNTP_Networks/README.md`](data/TNTP_Networks/README.md); [`CITATION.cff`](CITATION.cff) software metadata. |
| **Functional Structure & Tests** | YAML configuration loader ([`utils/config_loader.py`](utils/config_loader.py)), automated unit/mathematical-fidelity test suite ([`tests/test_framework.py`](tests/test_framework.py)), and CLI entry point (`python3 main.py --exp all --plot`). |
| **Environment & Packaging** | Modular layout (`core/`, `data/`, `modules/`, `experiments/`, `utils/`), [`pyproject.toml`](pyproject.toml), [`environment.yml`](environment.yml), [`requirements-lock.txt`](requirements-lock.txt), and [`Dockerfile`](Dockerfile). |
| **Result Provenance** | Deterministic multi-seed execution (`set_global_seed`), structured JSON/CSV outputs in `outputs/`, provenance & SHA-256 manifest ([`utils/provenance.py`](utils/provenance.py), `outputs/provenance_manifest.json`), and data-driven plotters (`utils/plot_generators/`). |

---

## 📚 The Four Methodological Pillars (Theoretical Modules)

### 1. Certified Link-Space Monotonicity (`Module 1`, Proposition 1)
- **Theory (Section 4 & Appendix B.1/B.3):** Combines link-space positive semidefiniteness on $\mathrm{range}(A)$ with logit entropy completion and derives formal **Weyl–Lipschitz local certification radii** $`r_m^{\mathrm{cert}} = \max\big(0, (\hat{\mu}_m + \mu_{\mathrm{ent}}/\sigma_{\max}^2(A\vert_{\mathcal{T}_{\mathcal{X}}}))/L_{\tilde{S}}\big)`$ around audited points, distinguishing formal analytical certification from empirical-Lipschitz auditing.
- **Implementation:** [`modules/mod1_spectral_monotony.py`](modules/mod1_spectral_monotony.py) and [`modules/hutchinson_trace.py`](modules/hutchinson_trace.py) (Double Reverse-Mode AD, Lanczos Rayleigh–Ritz, and Rademacher Hutchinson Sobolev alignment).

### 2. Dual-Timescale Implicit Adjoints & Exact LK Delay Stability (`Module 2`, Theorem 2)
- **Theory (Section 5 & Appendix A):** Solves the dual-timescale adjoint equations $`(\nabla_z H)^\top \nu = \nabla_z \mathcal{J}_{\mathrm{meta}}`$ and $`(D\bar{F})^\top \mu = \nabla_x \mathcal{J}_{\mathrm{meta}} - (\nabla_x H)^\top \nu`$, and constructs an **exponentially weighted discrete Lyapunov–Krasovskii (LK) functional** $V_k(q)$ yielding a delay-safe step-size bound with geometric contraction $q(\eta, h, \mu_F) \in (0, 1)$ alongside a matrix-free companion spectral criterion $\rho(C(\eta,h)) < 1$.
- **Implementation:** [`modules/mod2_implicit_adjoint.py`](modules/mod2_implicit_adjoint.py) (Matrix-Free Non-Symmetric BiCGSTAB + Arnoldi/GMRES solvers) and [`modules/delay_lk_bounds.py`](modules/delay_lk_bounds.py).

### 3. Multi-Platform Impossibility & Anchored ISS (`Module 3`, Theorem 3)
- **Theory (Section 6 & Appendix B.2):** Proves the **Anchor-Free First-Order Impossibility Theorem** ($\rho > 1$ for all $\eta > 0$ under PGD and for all sufficiently small $\eta > 0$ under OMD and internal zero-sum EMA filters in non-monotone rotational games) and derives an **Input-to-State Stability (ISS)** bound under noisy external reference anchors (with communication-lag limits mapped numerically).
- **Implementation:** [`modules/mod3_augmented_mfg.py`](modules/mod3_augmented_mfg.py), [`modules/optimistic_mirror.py`](modules/optimistic_mirror.py), and [`modules/lanczos_subspace.py`](modules/lanczos_subspace.py).

### 4. Runtime Welfare Envelopes & Master Cascaded Certificate (`Module 4`, Theorems 1 & 4)
- **Theory (Section 7):** Establishes an a posteriori minimax & state-adaptive Mahalanobis safety envelope (Theorem 1 / `thm:welfare_bound`) and unifies Modules 1, 2, and 4 into the **Master Cascaded Stability-to-Welfare Certificate** (Theorem 4 / `thm:master_cascaded`).
- **Implementation:** [`modules/mod4_minimax_welfare.py`](modules/mod4_minimax_welfare.py) and [`modules/variational_gap.py`](modules/variational_gap.py).

---

## ⚙️ Installation & Verification

```bash
cd Closed-Loop-Transportation-AI
pip install -r requirements.txt
```

### Run the Automated Unit & Mathematical Fidelity Test Suite
```bash
python3 -m unittest discover -s tests -v
```
*(Expected runtime: ~2 seconds; verifies all 4 modules, non-symmetric adjoint solvers, adaptive-shift eigenvalues, multi-OD simplex projections, and both `SiouxFalls` and `ChicagoSketch` TNTP parsers).*

---

## 🚀 Reproducing All Experiments, Tables, and Figures

Run individual experiments or the complete end-to-end pipeline:

```bash
# Core multi-seed experiments (10 seeds: 42..51)
python3 main.py --exp 1                     # Exp 1: Spectral Monotonicity, Weyl Audit & Phase Portraits (Sec. 8.2, Fig. 3)
python3 main.py --exp 2                     # Exp 2: Delay-Robustness & Dual Implicit Adjoints (Sec. 8.2, Fig. 4)
python3 main.py --exp 3                     # Exp 3: Multi-Platform MFG, IRLM, OMD & ISS Phase Grid (Sec. 8.3, Table 4, Fig. 5)
python3 main.py --exp 4                     # Exp 4: Welfare Bounds, Ablation & Master Cascaded Chain (Sec. 8.4, Tables 5–6, Fig. 6)
python3 main.py --exp 5 --config chicago    # Exp 5: Scalability on SiouxFalls, ChicagoSketch & up to |E|=30,000 (Sec. 8.5, Table 7, Fig. 7)

# Supplementary Sioux Falls multi-baseline & closed-loop benchmark (5 seeds: 42..46, ~44s on CPU)
python3 experiments/exp_sioux_falls_e01.py  # Sioux Falls 5-baseline SOTA (Table 3), 120D Mod. 2 delay & N=3 Mod. 3 competition

# Run ALL core experiments and generate all PDF figures + CSV/JSON artifacts
python3 main.py --exp all --plot
```

### Generated Artifacts
- **Structured JSON Summaries:** `outputs/exp1_summary.json` .. `outputs/exp5_summary.json`, plus `outputs/exp_sioux_falls_e01.json`
- **Provenance & Checksums:** `outputs/provenance_manifest.json` (generated by `utils/provenance.py` with git commit, runtime environment, and SHA-256 digests)
- **TikZ / PGFPlots CSV Tables:** `outputs/*.csv` and `utils/plot_generators/outputs/*.csv`
- **Publication PDF Figures:** `utils/plot_generators/outputs/fig1_*.pdf` through `fig5_*.pdf`

---

## 📂 Repository Structure

```text
Closed-Loop-Transportation-AI/
├── main.py                              # Unified CLI entry point
├── pyproject.toml                       # PEP 621 package specification
├── requirements.txt                     # Python dependency bounds
├── environment.yml                      # Conda environment specification
├── Dockerfile                           # Containerized reproduction recipe
├── LICENSE                              # MIT License
├── CITATION.cff                         # Archival citation metadata
├── configs/
│   ├── sioux_falls_config.yaml          # Sioux Falls benchmark & multi-seed config
│   └── chicago_config.yaml              # Chicago Sketch macroscopic config
├── data/
│   ├── topology_processor.py            # TNTP parser & sparse Helmert sigma_0 extractor
│   └── TNTP_Networks/
│       ├── README.md                    # Dataset provenance & licensing
│       ├── SiouxFalls/                  # 24 nodes, 76 links, 528 OD pairs
│       └── ChicagoSketch/               # 933 nodes, 2,950 links, 512 active OD corridors
├── core/
│   ├── network_physics.py               # BPR delays, Pigouvian tolls p*(f), Hessian m_J
│   ├── policy_network.py                # C^\infty Softplus link policy network
│   └── dual_timescale_env.py            # Coupled fast-AI / slow-human MSA simulator
├── modules/
│   ├── mod1_spectral_monotony.py        # Adaptive-shift lambda_min & Sobolev co-optimization
│   ├── hutchinson_trace.py              # Rademacher Frobenius & spectral trace estimators
│   ├── mod2_implicit_adjoint.py         # Non-symmetric BiCGSTAB/GMRES dual adjoint engine
│   ├── delay_lk_bounds.py               # Lyapunov-Krasovskii delay step controller
│   ├── mod3_augmented_mfg.py            # Multi-OD OMD & belief filter controller
│   ├── optimistic_mirror.py             # In-place multi-OD KKT simplex optimizer
│   ├── lanczos_subspace.py              # Matrix-free ARPACK IRLM subspace extractor
│   ├── mod4_minimax_welfare.py          # Minimax welfare bound optimizer (Theorem 1)
│   └── variational_gap.py               # Exact O(|P|) masked variational gap evaluator
├── experiments/
│   ├── exp1_bifurcation.py              # Experiment 1 (Sec. 8.2)
│   ├── exp2_delay_robustness.py         # Experiment 2 (Sec. 8.2)
│   ├── exp3_multi_agent_mfg.py          # Experiment 3 (Sec. 8.3)
│   ├── exp4_welfare_bounds.py           # Experiment 4 (Sec. 8.4)
│   └── exp5_scalability.py              # Experiment 5 (Sec. 8.5 & App. B)
├── utils/
│   ├── config_loader.py                 # YAML loader & deterministic seed manager
│   ├── math_utils.py                    # Batched sparse-dense COO tensor operations
│   └── plot_generators/                 # Data-driven PDF & CSV plotters (Figs 1-5)
└── tests/
    └── test_framework.py                # Automated unit & mathematical fidelity tests
```
