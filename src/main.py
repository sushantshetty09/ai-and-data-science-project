"""Run Review 2 training, exploratory analysis, and the classroom demo."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from analysis import explore
from final_review import generate_review
from eligibility import Application, BASE_NUMERIC, CATEGORIES, NUMERIC, UtilityAgent, features


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Loan Eligibility Prediction.csv"
OUTPUT = ROOT / "results"
SEED = 42


def load_data(path):
    raw = pd.read_csv(path)
    required = {"Customer_ID", "Loan_Status", "Gender", "Married", *BASE_NUMERIC, *CATEGORIES}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {', '.join(sorted(missing))}")
    data = raw.drop_duplicates().copy()
    if data["Customer_ID"].isna().any() or data["Customer_ID"].duplicated().any():
        raise ValueError("Expected one record per nonmissing customer ID")
    if set(data["Loan_Status"]) != {"N", "Y"}:
        raise ValueError("Loan_Status must contain both N and Y and no other values")
    for column in BASE_NUMERIC:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if data[column].dropna().isin([float("inf"), -float("inf")]).any() or data[column].lt(0).any():
            raise ValueError(f"Invalid numeric value in {column}")
    for column, categories in {**CATEGORIES, "Credit_History": (0, 1)}.items():
        if not data[column].dropna().isin(categories).all():
            raise ValueError(f"Unknown value in {column}")
    if data["Loan_Amount"].eq(0).any() or data["Loan_Amount_Term"].eq(0).any():
        raise ValueError("Loan amounts and terms must be positive")
    return raw, data


def preprocessing():
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                       OneHotEncoder(handle_unknown="ignore", sparse_output=False)), list(CATEGORIES)),
    ])


def train(path, output):
    output.mkdir(parents=True, exist_ok=True)
    raw, data = load_data(path)
    x = features(data)
    y = data["Loan_Status"].map({"N": 0, "Y": 1})
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=SEED,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    configs = {
        "majority_baseline": (DummyClassifier(strategy="most_frequent"), {}),
        "naive_bayes": (GaussianNB(), {
            "gaussiannb__var_smoothing": [1e-9, 1e-3, 1e-2, 1e-1, 1.0],
        }),
        "decision_tree": (DecisionTreeClassifier(random_state=SEED), {
            "decisiontreeclassifier__max_depth": [2, 3, 5, None],
            "decisiontreeclassifier__min_samples_leaf": [5, 15, 30],
            "decisiontreeclassifier__class_weight": [None, "balanced"],
        }),
    }
    searches = {}
    for name, (estimator, grid) in configs.items():
        search = GridSearchCV(make_pipeline(preprocessing(), estimator), grid,
                              scoring="balanced_accuracy", cv=cv, refit=True, error_score="raise")
        searches[name] = search.fit(x_train, y_train)
    cutoff = float(x_train["Amount_to_Income"].quantile(0.75))
    if not pd.notna(cutoff) or cutoff <= 0:
        raise ValueError("Training data must support a positive amount-to-income threshold")
    agent = UtilityAgent(cutoff)
    classifiers = ("naive_bayes", "decision_tree")
    bundle = {
        "estimators": {name: searches[name].best_estimator_ for name in classifiers},
        "high_ratio_cutoff": cutoff,
    }
    scores = {name: search.predict_proba(x_test)[:, 1] for name, search in searches.items()}
    scores["utility_agent"] = agent.approval_utility(*(scores[name] for name in classifiers))

    metrics, candidates = [], []
    predictions = pd.DataFrame({
        "Customer_ID": data.loc[x_test.index, "Customer_ID"],
        "actual_label": y_test.map({0: "N", 1: "Y"}),
    })
    for name, probability in scores.items():
        search = searches.get(name)
        predicted = search.predict(x_test) if search else (probability >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
        metrics.append({
            "model": name,
            "cv_balanced_accuracy": search.best_score_ if search else None,
            "cv_std": search.cv_results_["std_test_score"][search.best_index_] if search else None,
            "accuracy": accuracy_score(y_test, predicted),
            "balanced_accuracy": balanced_accuracy_score(y_test, predicted),
            "precision_Y": precision_score(y_test, predicted, zero_division=0),
            "recall_Y": recall_score(y_test, predicted),
            "recall_N": tn / (tn + fp),
            "f1_Y": f1_score(y_test, predicted),
            "roc_auc": roc_auc_score(y_test, probability),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "best_parameters": json.dumps(search.best_params_) if search else "",
        })
        predictions[f"{name}_prediction"] = pd.Series(predicted, index=x_test.index).map({0: "N", 1: "Y"})
        score_label = "approval_utility" if name == "utility_agent" else "probability_Y"
        predictions[f"{name}_{score_label}"] = probability
        if search is None:
            continue
        for params, mean, std, rank in zip(search.cv_results_["params"],
                                           search.cv_results_["mean_test_score"],
                                           search.cv_results_["std_test_score"],
                                           search.cv_results_["rank_test_score"]):
            candidates.append({"model": name, "parameters": json.dumps(params),
                               "cv_balanced_accuracy": mean, "cv_std": std, "rank_within_model": rank})
    pd.DataFrame(metrics).to_csv(output / "model_metrics.csv", index=False)
    pd.DataFrame(candidates).to_csv(output / "model_search.csv", index=False)
    predictions.sort_values("Customer_ID").to_csv(output / "holdout_predictions.csv", index=False)
    joblib.dump(bundle, output / "model.joblib")
    tree_pipeline = searches["decision_tree"].best_estimator_
    transform = tree_pipeline.named_steps["columntransformer"]
    tree = tree_pipeline.named_steps["decisiontreeclassifier"]
    tree_text = export_text(tree, feature_names=list(transform.get_feature_names_out()), decimals=4)
    (output / "decision_tree.txt").write_text(tree_text, encoding="utf-8")
    quality, counts, credit, numeric = explore(raw, data, output)
    generate_review(output)
    lines = [
        "# Review 2 run summary", "",
        f"- Input SHA-256: `{sha256(path.read_bytes()).hexdigest()}`",
        f"- Source rows: {len(raw)}. Columns: {len(raw.columns)}. Duplicate rows: {len(raw)-len(data)}.",
        f"- Missing cells in the source: {quality['missing'].sum()}.",
        f"- Historical labels: {counts['Y']} Y ({counts['Y']/len(data):.1%}), {counts['N']} N.",
        f"- Combined income median {numeric.loc['Total_Income', '50%']:,.0f}, "
        f"mean {numeric.loc['Total_Income', 'mean']:,.0f} and maximum {numeric.loc['Total_Income', 'max']:,.0f} "
        "in source units. The mean and upper tail suggest right skew.",
    ]
    for row in credit.itertuples():
        lines.append(f"- Credit-history code {row.group}: {row.historical_Y} of {row.applications} "
                     f"records have label Y ({row.historical_Y_rate:.1%}). This is a descriptive association.")
    lines.extend([
        f"- Split: {len(x_train)} training and {len(x_test)} holdout rows, stratified with seed {SEED}.",
        f"- Rule R2 threshold learned from training features: {cutoff:.6f}.",
        "", "![Exploratory charts](exploratory_analysis.png)", "",
        "These estimates describe a single small historical dataset. The observed label records a past "
        "decision and may reflect historical bias. This project is a classroom simulation.",
    ])
    lines.extend([
        "", "## Holdout comparison", "",
        "| Approach | Accuracy | Balanced accuracy | Y precision | Y recall | N recall | Y F1 | ROC AUC | TN / FP / FN / TP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in metrics:
        lines.append(
            f"| {row['model']} | {row['accuracy']:.1%} | {row['balanced_accuracy']:.1%} "
            f"| {row['precision_Y']:.1%} | {row['recall_Y']:.1%} | {row['recall_N']:.1%} "
            f"| {row['f1_Y']:.3f} | {row['roc_auc']:.3f} "
            f"| {row['tn']} / {row['fp']} / {row['fn']} / {row['tp']} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Trained Naive Bayes and Decision Tree. Review outputs: {output}")
    return bundle


def predict(bundle, facts):
    frame = features(pd.DataFrame([asdict(facts)]))
    models = {}
    for name, estimator in bundle["estimators"].items():
        models[name] = {
            "predicted_historical_label": "Y" if estimator.predict(frame)[0] == 1 else "N",
            "probability_Y": float(estimator.predict_proba(frame)[0, 1]),
        }

    tree_pipeline = bundle["estimators"]["decision_tree"]
    transform = tree_pipeline.named_steps["columntransformer"]
    tree = tree_pipeline.named_steps["decisiontreeclassifier"]
    values = transform.transform(frame)
    path = []
    for node in tree.decision_path(values).indices:
        feature = tree.tree_.feature[node]
        if feature >= 0:
            value = float(values[0, feature])
            threshold = float(tree.tree_.threshold[node])
            path.append({
                "transformed_feature": str(transform.get_feature_names_out()[feature]),
                "value": value,
                "operator": "<=" if value <= threshold else ">",
                "threshold": threshold,
            })
    models["decision_tree"]["decision_path"] = path
    agent = UtilityAgent(bundle["high_ratio_cutoff"])
    return {
        "models": models,
        **agent.assess(facts, models["naive_bayes"]["probability_Y"],
                       models["decision_tree"]["probability_Y"]),
    }


def demo(bundle):
    scenarios = json.loads((ROOT / "examples" / "demo_cases.json").read_text(encoding="utf-8"))
    return {name: predict(bundle, Application(**facts)) for name, facts in scenarios.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--data", type=Path, default=DATA)
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("train", help="regenerate the model and Review 2 evidence")
    subparsers.add_parser("demo", help="train and demonstrate three synthetic applications")
    prediction = subparsers.add_parser("predict", help="score an application JSON with a locally trained model")
    prediction.add_argument("application", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "predict":
            bundle = joblib.load(args.output / "model.joblib")
            facts = Application(**json.loads(args.application.read_text(encoding="utf-8")))
            print(json.dumps(predict(bundle, facts), indent=2))
        else:
            bundle = train(args.data, args.output)
            if args.command != "train":
                result = json.dumps(demo(bundle), indent=2)
                (args.output / "demo_predictions.json").write_text(result + "\n", encoding="utf-8")
                print(result)
    except (OSError, ValueError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
