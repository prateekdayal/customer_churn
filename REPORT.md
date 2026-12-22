# Customer churn — model improvement report

Repo: `prateekdayal/customer_churn` · Dataset: IBM Telco, 7,032 usable rows after cleaning, 26.6% churn · Date: 22 December 2026

## The problem with the original model

The notebook's Random Forest reported 78.5% accuracy, but accuracy is the wrong headline here: predicting "nobody churns" already scores 73.4%. What matters is catching churners, and the original model caught only **47%** of them (recall), with F1 0.54. It was also evaluated on a single non-stratified split, so the number itself was noisy.

## What I changed

1. **Stratified splits + 5-fold cross-validation** for every comparison below.
2. **Class weighting** (`class_weight='balanced'`) so the minority churn class counts.
3. **Feature engineering**: tenure group, average monthly spend over lifetime, current-vs-average charge ratio, number of add-on services, and explicit flags for month-to-month contract, fibre-optic and electronic-check payment.
4. **Model comparison**: Random Forest, histogram gradient boosting, logistic regression, and ensembles, with light hyperparameter tuning.
5. **Threshold tuning** on cross-validated predictions instead of defaulting to 0.5.

## Results (5-fold cross-validation, engineered features)

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Original Random Forest (single split, as in notebook) | 0.816 | 0.606 | 0.782 | 0.614 | 0.481 | 0.540 |
| Random Forest, balanced | 0.831 | 0.629 | 0.794 | 0.646 | 0.496 | 0.561 |
| Hist. gradient boosting, weighted, tuned | 0.848 | 0.658 | 0.756 | 0.527 | 0.791 | 0.632 |
| **Logistic regression, balanced, C=0.01** | **0.849** | **0.669** | 0.753 | 0.523 | **0.797** | 0.632 |
| Logistic regression @ threshold 0.56 | 0.849 | 0.669 | 0.779 | 0.563 | 0.749 | **0.643** |
| Ensemble (logistic + boosting + RF) | 0.846 | 0.662 | 0.775 | 0.559 | 0.728 | 0.632 |

Surprise of the exercise: plain logistic regression beats both tree ensembles on ranking quality (ROC-AUC and PR-AUC). The relationships in this dataset are mostly monotone, so a regularised linear model generalises best. Ensembling did not help.

## Recommended model

**Balanced logistic regression (C=0.01) on the engineered features, threshold 0.56.**

- Catches **74.9% of churners** (vs 47% originally) at 56.3% precision, F1 0.643 (vs 0.54).
- If a retention offer is cheap relative to losing a customer, drop the threshold to 0.5: recall rises to 79.7%, precision falls to 52.3%.
- Accuracy drops slightly versus the original — that is the right trade. The original was "accurate" by mostly predicting no churn.

## What actually drives churn

Permutation importance and segment rates agree:

- **Contract type dominates.** Month-to-month customers churn at 42.7%, one-year at 11.3%, two-year at 2.8%.
- **Tenure.** 53.3% of customers in their first 6 months churn; after 4 years it is 9.5%.
- **Fibre-optic internet** churns at 41.9% vs 19.0% for DSL and 7.4% for no internet — likely a price/expectation effect, since fibre customers also pay the highest monthly charges.
- **Electronic-check payment** churns at 45.3% vs ~15–17% for automatic payment methods.
- Higher monthly charges and a rising charge ratio (current bill vs lifetime average) both push churn up.
- Online security and tech support subscriptions are mildly protective.

Business read: the highest-leverage retention moves are converting month-to-month and electronic-check customers to annual contracts and autopay, and onboarding attention in the first 6 months — especially for fibre customers.

## Caveats

- This is the well-known IBM sample dataset, not live customer data; treat absolute numbers as illustrative.
- Threshold choice should ultimately be set by retention-offer cost vs customer lifetime value, not F1 alone.
- Next steps if this were production: probability calibration, SHAP explanations per customer, and a proper train/validation/test protocol with time-based splits.
