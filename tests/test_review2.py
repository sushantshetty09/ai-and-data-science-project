"""Preliminary checks for rules, inference, and evaluation artifacts."""
import json
from pathlib import Path
import sys
import unittest

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eligibility import Application, UtilityAgent
from main import demo, predict


class Review2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = ROOT / "results"
        cls.bundle = joblib.load(cls.output / "model.joblib")
        cls.facts = json.loads((ROOT / "examples" / "application.json").read_text())

    def test_demo_workflow(self):
        predictions = demo(self.bundle)
        self.assertEqual(predictions["no_demo_flags_expected"]["demo_outcome"], "No demo review flags")
        self.assertEqual({row["review_risk"] for row in predictions.values()}, {"Low", "Medium", "High"})
        self.assertTrue(predictions["credit_history_flag"]["rule_trace"][0]["triggered"])
        self.assertTrue(predictions["high_ratio_flag"]["rule_trace"][1]["triggered"])
        self.assertEqual(predict(self.bundle, Application(**self.facts)),
                         predictions["no_demo_flags_expected"])

    def test_rule_boundaries(self):
        facts = Application(**self.facts)
        decision = UtilityAgent(0.01).assess(facts, naive_bayes=0.25, decision_tree=0.75)
        self.assertEqual(decision["predicted_historical_label"], "Y")
        self.assertEqual(decision["utility"], {"approved": 0.5, "not_approved": 0.5})
        trace = decision["rule_trace"]
        self.assertTrue(trace[1]["triggered"])
        self.assertFalse(trace[2]["triggered"])
        self.assertTrue(trace[3]["triggered"])

    def test_reject_invalid_facts(self):
        for override in ({"Credit_History": 2}, {"Loan_Amount_Term": 0},
                         {"Loan_Amount": float("inf")}, {"Property_Area": "Unknown"},
                         {"Applicant_Income": 0, "Coapplicant_Income": 0}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                Application(**{**self.facts, **override})

    def test_holdout_evidence_matches_metrics(self):
        predictions = pd.read_csv(self.output / "holdout_predictions.csv")
        metrics = pd.read_csv(self.output / "model_metrics.csv")
        self.assertEqual(set(metrics["model"]), {"majority_baseline", "naive_bayes", "decision_tree", "utility_agent"})
        selected = metrics.loc[metrics["model"].eq("utility_agent")].iloc[0]
        model_prediction = predictions[f"{selected['model']}_prediction"]
        self.assertEqual(predictions["Customer_ID"].nunique(), 123)
        self.assertEqual(len(predictions), 123)
        self.assertEqual(int(selected[["tn", "fp", "fn", "tp"]].sum()), len(predictions))
        self.assertAlmostEqual(predictions["actual_label"].eq(model_prediction).mean(), selected["accuracy"])
        utility = predictions[["naive_bayes_probability_Y", "decision_tree_probability_Y"]].mean(axis=1)
        self.assertTrue(utility.sub(predictions["utility_agent_approval_utility"]).abs().lt(1e-12).all())
        self.assertTrue(utility.ge(0.5).map({True: "Y", False: "N"}).eq(model_prediction).all())


if __name__ == "__main__":
    unittest.main()
