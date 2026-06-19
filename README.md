# Credit Risk Scorecard

**End-to-end credit scoring project: from raw applicant data to an approval
policy that maximizes portfolio profit.**

This is the exact kind of work a risk / data team at a consumer-lending fintech
does every day: estimate each applicant's probability of default (PD), turn it
into a score, and decide *where to draw the approval line* to balance risk and
profit. The project is built around the classic Kaggle
[**Give Me Some Credit**](https://www.kaggle.com/c/GiveMeSomeCredit) task and
runs **out of the box** on a realistic synthetic dataset (no download or Kaggle
login required); it also works on the real data if you drop it in.

---

## Results

Trained on 30,000 applicants (default rate **8.3%**), evaluated on a held-out
30% test set.

| Model | AUC | Gini | KS |
|---|---|---|---|
| **Logistic regression (scorecard)** | **0.896** | **0.793** | **0.640** |
| Gradient boosting | 0.895 | 0.790 | 0.639 |

The simple, fully interpretable logistic-regression scorecard matches the
gradient boosting model here — a common and welcome outcome in credit risk,
where interpretability matters for regulators and business buy-in.

| ROC curves | KS separation |
|---|---|
| ![ROC](reports/roc_curves.png) | ![KS](reports/ks_curve.png) |

| Score distribution by class | Approval policy: risk vs. profit |
|---|---|
| ![Scores](reports/score_distribution.png) | ![Policy](reports/approval_policy.png) |

---

## From model to business decision

A model is only useful if it changes a decision. Here we translate predicted PD
into an **approval policy** — "approve the safest N% of applicants" — and score
each cut-off on default rate and expected profit (each good customer earns
`+2,000`, each default costs `-10,000` units):

| Approval rate | Approved | Bad rate | Expected P&L |
|---|---|---|---|
| 50% | 4,500 | 0.96% | 8,484,000 |
| 70% | 6,300 | 1.70% | 11,316,000 |
| 80% | 7,200 | 2.24% | 12,468,000 |
| **90%** | **8,100** | **3.37%** | **12,924,000** ← optimum |
| 100% (approve everyone) | 9,000 | 8.28% | 9,060,000 |

**Key insight:** the model lets us safely approve up to **90%** of applicants.
Approving the final, riskiest 10% (going from 90% → 100%) more than doubles the
bad rate (3.4% → 8.3%) and *destroys* profit (12.9M → 9.1M). That single chart
is the whole value of a scoring model: it turns risk ranking into money.

---

## Approach

1. **Data** (`src/data.py`) — synthetic generator that mimics the real dataset's
   columns, distributions, missing values and dependencies; or loads real Kaggle
   data if present.
2. **Features** (`src/features.py`) — median/zero imputation of missing values
   and winsorization of outliers (1st/99th percentiles).
3. **Models** (`src/model.py`) — a logistic-regression **scorecard** (scaled) and
   a gradient boosting model, compared head-to-head.
4. **Metrics** (`src/metrics.py`) — **AUC, Gini, KS** (the metrics credit teams
   actually use, instead of accuracy, which is misleading on a rare class).
5. **Score scaling** — PD is converted to a familiar **credit score** (FICO-style
   "points to double the odds" formula).
6. **Approval policy** — a profit (P&L) simulation across approval thresholds to
   find the optimal cut-off.

---

## How to run

```bash
pip install -r requirements.txt

# Run the full pipeline (trains models, writes charts + metrics to reports/)
python3 pipeline.py

# Launch the interactive risk dashboard
streamlit run app/streamlit_app.py
```

To use real data instead of synthetic, download `cs-training.csv` from the
[Kaggle competition](https://www.kaggle.com/c/GiveMeSomeCredit/data) and place it
in `data/` — see [`data/README.md`](data/README.md).

---

## Project structure

```
.
├── pipeline.py             # end-to-end run: train → evaluate → charts → metrics
├── requirements.txt
├── data/                   # data + download instructions (real CSV is gitignored)
├── src/
│   ├── data.py             # synthetic generator + real-data loader
│   ├── features.py         # missing values, outliers
│   ├── model.py            # logistic scorecard + gradient boosting + score scaling
│   └── metrics.py          # AUC, Gini, KS, approval-policy P&L
├── app/
│   └── streamlit_app.py    # interactive risk dashboard
└── reports/                # generated charts + metrics.json
```

---

## Next steps

Things I would add to take this from a portfolio project toward production:

- **WOE / Information Value** binning and feature selection (industry standard for scorecards)
- **Cross-validation** and hyperparameter tuning
- **Probability calibration** and a **PSI** stability monitor (population drift over time)
- **Reject inference** (the training data only contains *approved* customers)
- **Fairness / bias** checks across protected groups
- A proper experiment-tracking and model-registry setup

---

> **Note on the data.** The default dataset is **synthetic**, so the metrics are
> somewhat optimistic compared to the real Give Me Some Credit data (where strong
> models reach ~0.87 AUC). The synthetic generator exists so the project is fully
> reproducible without external downloads; the identical pipeline runs on the
> real data. Code comments are in Russian (the author's working language while
> learning); translating them to English is on the to-do list.
