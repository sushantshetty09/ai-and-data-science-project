# Review 2 run summary

- Input SHA-256: `bd8432f5bdc5ec5ecc405b1681002a282b0cb135ea2d5e649fde5241aa4f2220`
- Source rows: 614. Columns: 13. Duplicate rows: 0.
- Missing cells in the source: 0.
- Historical labels: 422 Y (68.7%), 192 N.
- Combined income median 5,416, mean 7,025 and maximum 81,000 in source units. The mean and upper tail suggest right skew.
- Credit-history code 0: 10 of 92 records have label Y (10.9%). This is a descriptive association.
- Credit-history code 1: 412 of 522 records have label Y (78.9%). This is a descriptive association.
- Split: 491 training and 123 holdout rows, stratified with seed 42.
- Rule R2 threshold learned from training features: 0.028050.

![Exploratory charts](exploratory_analysis.png)

These estimates describe a single small historical dataset. The observed label records a past decision and may reflect historical bias. This project is a classroom simulation.

## Holdout comparison

| Approach | Accuracy | Balanced accuracy | Y precision | Y recall | N recall | Y F1 | ROC AUC | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| majority_baseline | 69.1% | 50.0% | 69.1% | 100.0% | 0.0% | 0.817 | 0.500 | 0 / 38 / 0 / 85 |
| naive_bayes | 77.2% | 69.0% | 79.4% | 90.6% | 47.4% | 0.846 | 0.762 | 18 / 20 / 8 / 77 |
| decision_tree | 82.9% | 76.0% | 83.3% | 94.1% | 57.9% | 0.884 | 0.721 | 22 / 16 / 5 / 80 |
| utility_agent | 78.9% | 70.9% | 80.4% | 91.8% | 50.0% | 0.857 | 0.733 | 19 / 19 / 7 / 78 |
