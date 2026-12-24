# Early-Life Lithium-Ion Battery RUL Prediction with Cross-Dataset Evaluation

Physics-informed multitask neural network that predicts **state of health (SOH)** and **remaining useful life (RUL)** of lithium-ion cells from their **first ~100 cycles**, and tests whether the model still works on cells from laboratories it never trained on.

`PyTorch · BiGRU · Physics-informed loss · MMD domain adaptation · Leave-one-cell-out CV · Wilcoxon tests · SHAP-style gradient attribution`

M.Tech course project, School of Artificial Intelligence, Amrita Vishwa Vidyapeetham. Guide: Dr. Rahul Satheesh.

---

## 1. The problem

Replacing a battery too early wastes a usable cell; replacing it too late risks failure. Published models usually train and test on **one** dataset, so their reported accuracy says little about a new cell chemistry, form factor or charging protocol.

This project asks a narrower and more honest question: **does a physics-informed model trained on one lab's cells transfer to another lab's cells?**

## 2. Data

| Role | Dataset | Cells | Chemistry / form factor |
|---|---|---|---|
| Source (training) | MIT / Stanford / TRI fast-charging | ~124 | LFP-graphite, cylindrical 18650 |
| Target (held out) | Oxford Battery Degradation Dataset 1 | 8 | LCO-graphite, pouch |
| Target (held out) | NASA PCoE | 4 | LCO-graphite, cylindrical 18650 |
| Target (held out) | CALCE CS2 | 4 | LCO-graphite, prismatic |

Only the first ~100 cycles of each cell are used as input, so the model must forecast degradation it has not yet observed.

## 3. Method

- **Features:** dQ/dV curve-shape points, summary statistics, and a fitted physics prior (capacity-fade parameters), from early cycles only.
- **Model:** ~360K-parameter BiGRU encoder with two heads (SOH and RUL), trained multitask.
- **Physics loss:** penalises predictions that violate monotonic capacity fade.
- **Domain adaptation:** Maximum Mean Discrepancy (MMD) aligns source and target feature distributions.
- **Uncertainty:** Gaussian negative log-likelihood head.
- **Ablation A1–A4:** baseline → +physics → +domain adaptation → full model.

## 4. Results

Validation is **leave-one-cell-out** on the 8 Oxford cells, repeated over **5 random seeds** (40 training runs per configuration). Scores are RMSE of predicted remaining life, in cycles — lower is better.

| Configuration | Mean RMSE (cycles) | Std | Wilcoxon vs baseline |
|---|---|---|---|
| **Physics-informed (λ=0.08)** | **82.9** | 70.6 | **p = 0.016 (significant)** |
| Combined (physics + MMD) | 85.6 | 66.8 | p = 0.55 |
| A1 baseline (no physics, no MMD) | 85.8 | 68.5 | — |
| MMD domain adaptation (λ=0.01) | 95.6 | 46.7 | p = 0.74 |

**What this says:**

1. The **physics loss helps** — a small but statistically significant improvement over the baseline across 8 folds.
2. **MMD domain adaptation made things worse** on these cells, not better. This is reported as-is rather than dropped.
3. The **standard deviation (~70 cycles) is almost as large as the mean error**, so any single-run number from this pipeline is unreliable. That is exactly why the leave-one-cell-out + multi-seed protocol exists here.
4. Direction of transfer is **domain-dependent**: adaptation that helps on one target lab can hurt on another whose form factor and charging protocol differ from the source.

With 8 folds the Wilcoxon test has low power, so a non-significant result means *not proven*, not *proven equal*.

## 5. Efficiency

| | Full model | GRU baseline |
|---|---|---|
| Parameters | 360,516 | 23,298 |
| Model size | 1.38 MB | 0.09 MB |
| Inference | 0.112 ms / sample | 0.027 ms / sample |

Small enough to run on an embedded battery-management controller.

## 6. Limitations

- Target datasets have only 4–8 cells each, so statistical power is low.
- SOH-head uncertainty is **poorly calibrated on target domains** (coverage collapses at low nominal confidence); this is measured and reported in the notebook, not fixed.
- Residuals on the target domain are consistently negative — the model **underestimates** remaining life on unseen cells.
- Results come from public cycling datasets, not from field data.

## 7. Running it

The notebook (`battery_rul_domain_adaptation.ipynb`) was written for Kaggle with a T4 GPU, Python 3.12 and PyTorch 2.10. It expects the four public datasets as Kaggle inputs; paths are set in the configuration cell at the top.

## 8. References

- Severson et al., *Data-driven prediction of battery cycle life before capacity degradation*, Nature Energy, 2019.
- Birkl, *Oxford Battery Degradation Dataset 1*, University of Oxford, 2017.
- NASA Prognostics Center of Excellence battery dataset.
- CALCE Battery Research Group, University of Maryland, CS2 dataset.
