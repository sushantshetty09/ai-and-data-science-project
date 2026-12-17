"""Storage tests. The database test runs only when DATABASE_URL (or .env.local) is available."""

import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from storage import Store, load_env_file
from web import clean_details

load_env_file(ROOT / ".env.local")


class CleanDetailsTests(unittest.TestCase):
    def test_keeps_known_fields_and_trims(self):
        cleaned = clean_details({"name": "  Asha  ", "phone": "9" * 40, "purpose": "Home",
                                 "existing_emi": 300, "interest_rate": 9.5, "extra": "drop"})
        self.assertEqual(cleaned, {"name": "Asha", "phone": "9" * 20, "purpose": "Home",
                                   "existing_emi": 300, "interest_rate": 9.5})

    def test_rejects_bad_values(self):
        self.assertIsNone(clean_details({"name": "", "existing_emi": -1, "interest_rate": True}))
        self.assertIsNone(clean_details("not a dict"))


@unittest.skipUnless(os.environ.get("DATABASE_URL"), "DATABASE_URL not set")
class NeonStoreTests(unittest.TestCase):
    def test_save_and_read_back(self):
        store = Store.from_env()
        store.init()
        self.addCleanup(store.close)
        result = {"decision": "Approved", "approval_score": 0.75,
                  "models": {"naive_bayes": 0.7, "decision_tree": 0.8}}
        row_id = store.save({"Loan_Amount": 150}, {"name": "Test row"}, result)
        with store.connect() as conn:
            row = conn.execute("SELECT inputs, details, decision FROM assessments WHERE id = %s",
                               (row_id,)).fetchone()
            conn.execute("DELETE FROM assessments WHERE id = %s", (row_id,))
        self.assertEqual(row, ({"Loan_Amount": 150}, {"name": "Test row"}, "Approved"))
