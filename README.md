# Analytical Study of RL-Based Sublattice Sieving Scheduling and High-Dimensional Orthogonality Collapse
### A Systematic Exploration of SVP Resolution from 20D to 80D

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![G6K](https://img.shields.io/badge/G6K-Progressive%20Sieving-green.svg)](https://github.com/fplll/g6k)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Abstract:** This repository documents the systematic evolution of utilizing Proximal Policy Optimization (PPO) to schedule sublattice enumeration and the General Sieve Kernel (G6K) for the Shortest Vector Problem (SVP), spanning dimensions from 20D to 80D. While we achieved a **78% LLL-breakthrough rate at 70D**, advancing to 80D with extreme integer magnitudes reaching \(10^{90}\) revealed a fundamental physical boundary: catastrophic Gram-Schmidt Orthogonalization (GSO) collapse, policy collapse under strict anti-explosion sandboxes, and the irreconcilability between local sublattice optimization and global orthogonality.

---

## 📄 Full Paper
The complete academic paper is available in the `docs/` directory:
- 📘 [**A Systematic Exploration from 20D to 80D (PDF)**](./docs/A%20Systematic%20Exploration%20from%2020D%20to%2080D.pdf)

---

## 📊 Key Findings & Experimental Summary

| Dimension | Primitive / Action Space | Best Result / Behavior | Core Bottleneck / Analysis |
| :--- | :--- | :--- | :--- |
| **20D – 30D** | Local 2D/3D Gaussian Reduction (Log-Space OD) | **78% LLL breakthrough** | "Second-round deadlock": >95% of local actions become no-ops post-LLL |
| **40D – 50D** | Continuous sliding window (\(K=40\)) + BKZ Enumeration | **63% LLL breakthrough** | Local fine-tuning hits mathematical ceiling |
| **60D – 70D** | Multi-scale start pool + Sliding window (\(K=55\), 78.5% coverage) | **78% LLL breakthrough, 17% BKZ(40) surpassing** | Support-set coverage law (\(K/n > 75\%\)) holds; optimal regime for RL scheduling |
| **80D (Extreme \(10^{90}\))** | PPO + G6K Progressive Sieving + MPFR 256-bit Sandbox | **0% breakthrough (Policy Collapse)** | Weak LLL triggers GSO numerical avalanche; strict sandbox causes agent to reject all actions (`accept=0`), degenerating into a "no-op" policy identical to LLL(0.99) |

---

## 🧠 Root Cause Analysis: Why RL Fails at 80D
1. **Numerical Avalanche of Weak Reduction:** Initializing with `LLL(0.7)` on \(10^{90}\) integer lattices causes GSO projection denominators to approach zero, triggering catastrophic cancellation (basis length explodes from ~3,700 to >18,000).
2. **Sandbox Locking & Policy Collapse:** Under the strict rule *"global shortest vector must strictly decrease"*, locally short vectors from G6K (e.g., 3,900) cannot beat the LLL(0.99) baseline (~3,700). Facing continuous penalties, the agent learns a conservative "lie-flat" policy (`accept=0` > 95%).
3. **Local Sublattice vs. Global GSO Contradiction:** Reinserting locally optimized sublattice vectors into the 80D basis causes severe projection distortion in the remaining dimensions, destroying global orthogonality.
4. **Sample Efficiency Trap:** A 3,242-dimensional state space combined with 0.8s/step G6K sieving makes credit assignment across 100,000+ steps infeasible for flat single-agent PPO.

---

## 📁 Repository Structure

```text
SVP-RL-80D-Exploration/
├── code/                  # Training and evaluation scripts
│   ├── train_80d_planB_v4.py      # Final Plan B v4 training script (Global peak-shaving / G6K)
│   ├── train_80d_ultimate_pro.py  # Earlier Pro version (MPFR 256-bit + multi-action PPO)
│   ├── eval_80d_planB_v4.py       # Evaluation script for v4 model
│   └── ...                        # Other ablation / enumeration comparison scripts
├── demo/                  # Sample 80D extreme lattice files (q-ary, up to 10^90)
├── docs/                  # Academic paper & documentation
│   └── A Systematic Exploration from 20D to 80D.pdf
├── models/                # Saved PPO policy weights (.pth)
├── requirements.txt       # Python dependencies
└── README.md
