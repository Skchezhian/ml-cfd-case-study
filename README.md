# ML Case Study: How AI Reduces CFD Simulation Costs in Automotive Design

**Format:** End-to-end Jupyter notebook — structured as a consulting deliverable  
**Audience:** Engineering VPs and technical leads in automotive/aerospace

---

## Executive Summary

CFD simulation is the backbone of aerodynamic design — and its biggest bottleneck. A single high-fidelity RANS simulation takes **4–12 hours** on an HPC cluster. Exploring 500 design variants takes **weeks and thousands of dollars**.

This case study shows how a neural network surrogate model reduces that to **seconds and cents**, while maintaining prediction accuracy within 4%.

---

## What this notebook covers

| Section | Content |
|---------|---------|
| 1. Business context | Why CFD is the bottleneck; cost/time breakdown |
| 2. Dataset | Synthetic aerodynamic data (8 geometry parameters → Cd, Cl) |
| 3. EDA | Feature correlations; which parameters drive drag most |
| 4. Model comparison | Gradient Boosting vs Random Forest vs Neural Network |
| 5. Error analysis | Parity plots, residual distributions, confidence bounds |
| 6. Feature importance | Engineering insights from the trained model |
| 7. Design space exploration | 2D parameter sweeps in real time |
| 8. Business impact | ROI quantification: cost savings, time savings, designs explored |
| 9. Conclusions | Production roadmap; connection to Neural Concept platform |

---

## Key results

| Metric | Value |
|--------|-------|
| Best model (MLP) R² | >0.99 |
| Drag coefficient MAPE | <4% |
| Inference speedup vs CFD | ~300,000× |
| Cost per 500-variant study (surrogate) | <$0.01 |
| Cost per 500-variant study (full CFD) | ~$4,000 |

---

## Quickstart

```bash
pip install -r requirements.txt

# Run as script
python notebooks/cfd_surrogate_case_study.py

# Or convert to Jupyter notebook
pip install jupytext
jupytext --to notebook notebooks/cfd_surrogate_case_study.py
jupyter notebook notebooks/cfd_surrogate_case_study.ipynb
```

---

## What makes this different from a typical ML notebook

Most ML portfolios show model accuracy metrics. This notebook is structured as a **consulting deliverable** — it leads with business context, quantifies ROI, and ends with a production roadmap. That's the framing that matters when presenting to a VP of Engineering or a Head of Aerodynamics.

---

## Project structure

```
ml-cfd-case-study/
├── notebooks/
│   └── cfd_surrogate_case_study.py   # Main case study (also .ipynb)
├── figures/                          # Generated plots
├── utils/
└── requirements.txt
```
