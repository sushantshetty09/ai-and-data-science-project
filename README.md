# Financial Loan Risk Evaluation System · Final project

This college project predicts the historical loan status in the supplied 614-row dataset and demonstrates how a utility agent combines Gaussian Naive Bayes and Decision Tree outputs to predict eligibility, explain the result, and assign a Low, Medium, or High review indication. A reproducible pipeline prepares the data, compares classifiers, evaluates the selected model and generates exploratory analysis.

For final testing, evaluation and the presentation walkthrough, see [Review 3](REVIEW_3.md).

## Open the browser UI

On Windows, double-click `Run_UI.bat`, or run `python src/web.py` with Python 3.12 and the requirements installed. Open http://127.0.0.1:8765, enter the applicant's details and click **Check eligibility**. The page shows the decision, the combined approval score and each model's score.

API: `POST /api/evaluate` with the application JSON (see `examples/application.json`). `GET /health` returns `{"status": "ok"}`.

## Deploy on Render

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint** and select the repository. `render.yaml` creates a Python web service.
3. Render runs `pip install -r requirements.txt`, then `python src/web.py`. The server binds to `0.0.0.0` on Render's `PORT` and uses `/health` as its health check.
4. When Render asks for `DATABASE_URL`, paste the **pooled** connection string from the Neon console (Connect → Pooled connection). The service runs in Render's Ohio region, next to the Neon database in AWS us-east-2.

## Saved assessments (Neon Postgres)

When `DATABASE_URL` is set, every assessment is saved to the `assessments` table, created automatically on startup. Locally the server reads it from `.env.local`, which `neon deploy` or `neon env pull` writes and git ignores. Each row holds the nine model inputs, the decision and scores, and the optional name, phone, purpose, existing repayments and interest rate only when the applicant ticks the consent box. Without `DATABASE_URL` the app works the same and saves nothing. View the data in the Neon console under Tables.

## Run the project from the terminal

Extract the ZIP, open a terminal in the extracted folder containing this README, and use Python 3.12. On Windows with the Python launcher installed, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/main.py demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS or Linux, run:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/main.py demo
.venv/bin/python -m unittest discover -s tests -v
```

The demo trains the models, refreshes `results/`, and prints three synthetic applications with their model prediction and rule trace. For training alone use `src/main.py train`. For one application copy and edit `examples/application.json` and pass it to `src/main.py predict examples/application.json` using the same Python executable. The original `src/main.py` entry point also runs the full demo when called without arguments.

## Review 2 assessment evidence

| Requirement | Implementation and evidence |
| --- | --- |
| AI algorithms and problem-solving techniques | Majority-class baseline, Gaussian Naive Bayes and Decision Tree. Five-fold stratified grid search compares candidate settings using balanced accuracy. See `results/model_search.csv`, `results/model_metrics.csv`, and `results/decision_tree.txt`. |
| Knowledge representation and reasoning | A typed application stores categorical and numeric facts. Derived facts and the model score feed three explicit rules. Each prediction prints every rule and whether it fired. See `src/eligibility.py` and `results/demo_predictions.json`. |
| AI integration and system development | One command connects data validation, feature engineering, training, held-out comparison, model persistence, utility scoring and rule inference. Another command reloads the fitted pipeline for an individual JSON application. |
| Progress demonstration and initial testing | Three synthetic cases spanning Low, Medium, and High review risk, four regression checks, and 123 held-out predictions. See `examples/`, `tests/`, `results/test_run.txt`, and `results/holdout_predictions.csv`. |
| IDA core data science development | Inspect the original CSV, validate the schema and labels, remove exact duplicates, and build features. Median/mode imputation, scaling and one-hot encoding fit within each training fold. |
| IDA exploratory analysis | See `results/summary.md` and `results/exploratory_analysis.png` for findings, plus CSVs for data quality, descriptive statistics, class counts, group rates and numeric correlations. |

## Explain it in the review

1. **Start with the data.** `Loan_Status` is the target. `Y` and `N` are recorded outcomes. Customer ID is used only to identify held-out rows. Gender and marital status are used for descriptive group summaries. The models use the remaining nine application fields and two derived fields.
2. **Show the derived facts.** Combined income is applicant income plus coapplicant income. The amount-to-income feature divides the recorded loan amount by combined income in the CSV's units. This feature uses the raw recorded values and is a classroom proxy. The file does not establish a repayment schedule or document the currency scale.
3. **Explain the search.** Train on 491 rows and tune each classifier with five stratified folds using balanced accuracy. Gaussian Naive Bayes estimates class scores from feature distributions under a conditional independence assumption. Correlated inputs and one-hot categories make that assumption approximate. The Decision Tree learns feature splits. Its exported thresholds and live decision path use standardized numeric inputs.
4. **Explain the utility agent.** It gives both models equal weight. Approval utility is the mean of their Y scores and Not Approved utility is one minus that mean. The agent predicts Approved when approval utility reaches 0.50, including ties. This is a fixed classroom utility policy. It was defined independently of the held-out labels.
5. **Run the demo.** R1 flags credit-history code 0. R2 flags a loan-amount-to-income proxy at or above the training 75th percentile. R3 flags approval utility below 0.50. R4 flags model scores on opposite sides of the cutoff. With zero flags the review indication is Low, with one flag it is Medium, and with two or more it is High. The first example is Low. Changing the first case's loan amount to 300 raises the indication to Medium while the eligibility prediction stays Approved. Changing the first case's credit-history code to 0 raises the indication to High. The output includes each model score and the tree's decision path.
6. **Explain the EDA.** The dataset has 422 Y labels and 192 N labels. Combined income is right-skewed, and historical Y rates differ sharply by credit-history code. Property-area Y rates range from 61.5% in Rural records (179 applications) to 76.8% in Semiurban records (233 applications). These group differences describe the sample. They cannot establish causation or fairness.

## Preliminary holdout results

| Approach | Accuracy | Balanced accuracy |
| --- | ---: | ---: |
| Majority baseline | 69.1% | 50.0% |
| Naive Bayes | 77.2% | 69.0% |
| Decision Tree | 82.9% | 76.0% |
| Combined utility agent | 78.9% | 70.9% |

All approaches use the same 123 held-out applications. The tree had the highest accuracy and balanced accuracy in this split. Naive Bayes had the highest ROC AUC. The combined agent provides a traceable decision from both scores. See `results/summary.md` for precision, recall, F1, ROC AUC and confusion counts.

The historical label can reflect past decision patterns and bias. Model scores are uncalibrated, and the Low/Medium/High levels are heuristic review flags. The dataset has no repayment or default labels. This project is intended for classroom use. The dataset, source code and generated evidence are included. A fresh local environment is built from `requirements.txt`.

Load only the bundled model or models you generate locally. Python's joblib format can execute code when loading untrusted files.
