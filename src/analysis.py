"""Exploratory outputs for the supplied historical dataset."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from eligibility import features


def explore(raw, data, output: Path):
    engineered = features(data)
    quality = pd.DataFrame({
        "dtype": raw.dtypes.astype(str),
        "missing": raw.isna().sum(),
        "distinct": raw.nunique(),
    })
    quality.to_csv(output / "data_quality.csv", index_label="column")
    numeric = engineered.select_dtypes("number")
    summary = numeric.describe().T
    summary.to_csv(output / "numeric_summary.csv", index_label="feature")
    numeric.corr().to_csv(output / "numeric_correlations.csv", index_label="feature")
    counts = data["Loan_Status"].value_counts().reindex(["N", "Y"])
    counts.rename("applications").to_csv(output / "class_balance.csv", index_label="status")

    records = []
    for field in ["Credit_History", "Property_Area", "Education", "Self_Employed",
                  "Gender", "Married", "Dependents"]:
        grouped = data.groupby(field, dropna=False)["Loan_Status"]
        for group, labels in grouped:
            records.append({
                "feature": field, "group": group, "applications": len(labels),
                "historical_Y": int(labels.eq("Y").sum()), "historical_Y_rate": labels.eq("Y").mean(),
            })
    groups = pd.DataFrame(records)
    groups.to_csv(output / "group_rates.csv", index=False)
    credit = groups[groups["feature"] == "Credit_History"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    counts.plot.bar(ax=axes[0, 0], color=["#cf744d", "#287a8a"], rot=0)
    axes[0, 0].set(title="Historical loan status", ylabel="Applications", xlabel="Recorded status")
    axes[0, 1].hist(engineered["Total_Income"].dropna(), bins=30, color="#287a8a")
    axes[0, 1].set(title="Combined income distribution", xlabel="Income (CSV units)", ylabel="Applications")
    axes[1, 0].hist(engineered["Loan_Amount"].dropna(), bins=30, color="#287a8a")
    axes[1, 0].set(title="Loan amount distribution", xlabel="Loan amount (CSV units)", ylabel="Applications")
    axes[1, 1].bar(credit["group"].astype(str), credit["historical_Y_rate"], color="#287a8a")
    axes[1, 1].set(title="Historical Y rate by credit-history code", xlabel="Credit history", ylabel="Y proportion", ylim=(0, 1))
    fig.savefig(output / "exploratory_analysis.png", dpi=150)
    plt.close(fig)
    return quality, counts, credit, summary
