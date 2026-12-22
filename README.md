# Customer Churn Prediction

Predicting telecom customer churn on the IBM Telco dataset (7,043 customers, 26.6% churn).

## Results

Balanced logistic regression on engineered features, evaluated with stratified
5-fold cross-validation:

| Metric | Original Random Forest | Improved model |
|---|---|---|
| ROC-AUC | 0.816 | **0.849** |
| PR-AUC | 0.606 | **0.669** |
| Churn recall | 0.47 | **0.75** |
| Precision | 0.61 | 0.56 |
| F1 | 0.54 | **0.64** |

The original model's 78.5% accuracy hid the fact that it missed over half of
churning customers. The improved model trades a little accuracy for catching
three-quarters of churners — the right trade for retention.

Full analysis, model comparison and business insights: [REPORT.md](REPORT.md)

## Key churn drivers

- Month-to-month contracts churn at 42.7% vs 2.8% for two-year contracts
- 53.3% of customers churn within their first 6 months
- Fibre-optic internet (41.9%) and electronic-check payment (45.3%) are strong risk signals

## Run it

```bash
pip install -r requirements.txt
python churn_model.py
```

## Files

- `customerchurn.csv` — dataset
- `churn_model.py` — improved model with cross-validated evaluation
- `REPORT.md` — model improvement report
- `Untitled2.ipynb` — original exploratory analysis and Random Forest baseline
