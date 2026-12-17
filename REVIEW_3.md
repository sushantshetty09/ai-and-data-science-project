# Review 3 · Testing, evaluation and final demonstration

## Live demonstration

1. Extract the ZIP. On Windows, double-click `Run_UI.bat` and leave its window open. The browser opens at http://127.0.0.1:8765.
2. Click **Medium review case**. Point to **Approved**, the two model scores and their average, and the flagged amount-to-income rule.
3. Change the loan amount from **300** to **100** and evaluate again. The predicted eligibility stays Approved and the review level drops to Low. Click **High review case** to show Not Approved with multiple review flags.
4. Open **Decision Tree path** to show the feature splits used for the case. The displayed values are preprocessed values. Open **Show dataset charts** for the data analysis.
5. Scroll to **Final model evaluation** and open the ROC curves and confusion matrix. Explain the test results below.

## Test protocol and results

The supplied dataset contains 614 historical applications. The reproducible stratified split uses 491 records for training and 123 for holdout evaluation. Model settings are selected with five-fold stratified cross-validation on the training records. Imputation, scaling, and encoding are fitted inside each training fold. The agent's equal weights and 0.50 decision cutoff are fixed. Its amount-to-income rule uses the 75th percentile from the training split.

| Approach | Accuracy | Balanced accuracy | ROC AUC |
| --- | ---: | ---: | ---: |
| Majority baseline | 69.1% | 50.0% | 0.500 |
| Gaussian Naive Bayes | 77.2% | 69.0% | 0.762 |
| Decision Tree | 82.9% | 76.0% | 0.721 |
| Combined utility agent | 78.9% | 70.9% | 0.733 |

The Decision Tree performed best on accuracy and balanced accuracy. Naive Bayes ranked approvals ahead of rejections most effectively by ROC AUC. The combined agent got 97 of 123 historical decisions right. It predicted approval for 19 past rejections and rejection for 7 past approvals. Its contribution is the combined score and explicit review rules. `results/agent_errors.csv` lists the 26 prediction errors for inspection.

The review level measures rule flags. The dataset only records historical decisions, so these tests measure agreement with those decisions. They do not validate repayment risk, rule usefulness to real reviewers, or performance on applicants from other datasets.

## Evidence for submission

| Review 3 component | Evidence |
| --- | --- |
| Testing | `results/test_run.txt` and `tests/` cover inference, rule boundaries, invalid inputs, the three browser demo cases through the local HTTP API, manual edits, and evaluation artifacts. |
| AI evaluation | `results/model_metrics.csv`, `results/model_search.csv`, `results/holdout_predictions.csv`, and `results/decision_tree.txt`. |
| IDA evaluation | `results/summary.md`, `results/exploratory_analysis.png`, `results/final_evaluation.png`, and `results/agent_errors.csv`. |
| Final demonstration | `Run_UI.bat`, the editable application form, preset cases, model scores and explanations, and evaluation results in the browser. |

To reproduce the evidence, use the project Python environment and run `python src/main.py demo` followed by `python -m unittest discover -s tests -v`.
