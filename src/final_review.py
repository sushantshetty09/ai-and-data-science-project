"""Generate Review 3 evaluation evidence from the held-out predictions."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


APPROACHES = {
    "majority_baseline": "Majority baseline",
    "naive_bayes": "Naive Bayes",
    "decision_tree": "Decision Tree",
    "utility_agent": "Combined agent",
}


def generate_review(output: Path):
    metrics = pd.read_csv(output / "model_metrics.csv").set_index("model")
    predictions = pd.read_csv(output / "holdout_predictions.csv")
    actual = predictions["actual_label"]
    chart, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for name, title in APPROACHES.items():
        column = "utility_agent_approval_utility" if name == "utility_agent" else f"{name}_probability_Y"
        RocCurveDisplay.from_predictions(actual.eq("Y"), predictions[column], name=title, ax=axes[0])
    axes[0].plot([0, 1], [0, 1], ":", color="#64748b")
    axes[0].set_title("Ranking historical decisions")
    axes[0].legend(fontsize=8)
    agent = metrics.loc["utility_agent"]
    matrix = [[int(agent["tn"]), int(agent["fp"])], [int(agent["fn"]), int(agent["tp"])]]
    ConfusionMatrixDisplay(np.array(matrix), display_labels=["N", "Y"]).plot(
        ax=axes[1], colorbar=False, cmap="Greens"
    )
    axes[1].set_title("Combined agent confusion matrix")
    chart.savefig(output / "final_evaluation.png", dpi=145)
    plt.close(chart)

    errors = predictions.loc[
        predictions["utility_agent_prediction"].ne(actual),
        ["Customer_ID", "actual_label", "utility_agent_prediction",
         "naive_bayes_probability_Y", "decision_tree_probability_Y", "utility_agent_approval_utility"],
    ]
    errors.to_csv(output / "agent_errors.csv", index=False)
    payload = {
        "holdout_count": len(predictions),
        "approaches": [
            {"name": title, **{field: float(metrics.at[key, field]) for field in
                              ("accuracy", "balanced_accuracy", "roc_auc")}}
            for key, title in APPROACHES.items()
        ],
        "false_approvals": int(agent["fp"]),
        "false_rejections": int(agent["fn"]),
    }
    (output / "final_evaluation.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
