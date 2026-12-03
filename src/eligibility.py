"""Application facts, feature engineering, and explicit review rules."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import pandas as pd


CATEGORIES = {
    "Education": ("Graduate", "Not Graduate"),
    "Self_Employed": ("Yes", "No"),
    "Property_Area": ("Rural", "Semiurban", "Urban"),
}
BASE_NUMERIC = [
    "Dependents", "Applicant_Income", "Coapplicant_Income", "Loan_Amount",
    "Loan_Amount_Term", "Credit_History",
]
NUMERIC = BASE_NUMERIC + ["Total_Income", "Amount_to_Income"]


@dataclass(frozen=True)
class Application:
    Dependents: int
    Applicant_Income: float
    Coapplicant_Income: float
    Loan_Amount: float
    Loan_Amount_Term: int
    Credit_History: int
    Education: str
    Self_Employed: str
    Property_Area: str

    def __post_init__(self):
        for field, allowed in CATEGORIES.items():
            if getattr(self, field) not in allowed:
                raise ValueError(f"{field} must be one of {', '.join(allowed)}")
        for field in BASE_NUMERIC:
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
                raise ValueError(f"{field} must be a finite nonnegative number")
        if self.Dependents % 1 or self.Loan_Amount_Term % 1:
            raise ValueError("Dependents and loan term must be whole numbers")
        if self.Credit_History not in (0, 1):
            raise ValueError("Credit_History must be 0 or 1")
        if self.Loan_Amount <= 0 or self.Loan_Amount_Term <= 0:
            raise ValueError("Loan amount and term must be positive")
        total = self.Applicant_Income + self.Coapplicant_Income
        if not isfinite(total) or total <= 0 or not isfinite(self.Loan_Amount / total):
            raise ValueError("Combined income and the resulting ratio must be finite and positive")


def features(frame):
    result = frame[BASE_NUMERIC + list(CATEGORIES)].copy()
    result["Total_Income"] = result["Applicant_Income"] + result["Coapplicant_Income"]
    result["Amount_to_Income"] = result["Loan_Amount"].div(
        result["Total_Income"].where(result["Total_Income"] > 0)
    )
    return result



@dataclass(frozen=True)
class UtilityAgent:
    """Combine model scores and explain the resulting review indication."""

    high_ratio_cutoff: float

    @staticmethod
    def approval_utility(naive_bayes, decision_tree):
        return (naive_bayes + decision_tree) / 2

    def assess(self, application, naive_bayes, decision_tree):
        approval = self.approval_utility(naive_bayes, decision_tree)
        ratio = application.Loan_Amount / (application.Applicant_Income + application.Coapplicant_Income)
        checks = [
            ("R1", application.Credit_History == 0, "Credit_History is coded 0"),
            ("R2", ratio >= self.high_ratio_cutoff, "Amount-to-income ratio reaches the training 75th percentile"),
            ("R3", approval < 0.5, "Combined approval utility is below 0.50"),
            ("R4", (naive_bayes >= 0.5) != (decision_tree >= 0.5),
             "Model approval scores are on opposite sides of the 0.50 cutoff"),
        ]
        flag_count = sum(triggered for _, triggered, _ in checks)
        risk = ["Low", "Medium", "High"][min(flag_count, 2)]
        approved = approval >= 0.5
        return {
            "predicted_historical_label": "Y" if approved else "N",
            "predicted_eligibility": "Approved" if approved else "Not Approved",
            "utility": {"approved": approval, "not_approved": 1 - approval},
            "review_risk": risk,
            "demo_outcome": "Manual review" if flag_count else "No demo review flags",
            "amount_to_income": ratio,
            "high_ratio_cutoff": self.high_ratio_cutoff,
            "rule_trace": [
                {"rule": rule, "triggered": bool(triggered), "condition": description}
                for rule, triggered, description in checks
            ],
        }
