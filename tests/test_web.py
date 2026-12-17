"""Integration tests against a real local HTTP server and model bundle."""

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from web import Handler, OUTPUT, ROOT

CASES = json.loads((ROOT / "examples/demo_cases.json").read_text(encoding="utf-8"))


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.server.bundle = joblib.load(OUTPUT / "model.joblib")
        cls.worker = Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join()

    def get(self, route):
        with urlopen(self.base + route, timeout=5) as response:
            return response.read()

    def evaluate(self, application):
        request = Request(self.base + "/api/evaluate", json.dumps(application).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            return json.load(response)

    def test_page_and_health(self):
        self.assertIn(b"Start an assessment", self.get("/"))
        self.assertIn(b"Check eligibility", self.get("/app"))
        self.assertIn(b"<svg", self.get("/logo.svg"))
        self.assertIn(b"--brand", self.get("/styles.css"))
        self.assertEqual(json.loads(self.get("/health")), {"status": "ok"})

    def test_cases_and_manual_edit(self):
        for name, label in (
            ("no_demo_flags_expected", "Approved"),
            ("high_ratio_flag", "Approved"),
            ("credit_history_flag", "Not Approved"),
        ):
            with self.subTest(case=name):
                result = self.evaluate(CASES[name])
                self.assertEqual(result["decision"], label)
                self.assertEqual(set(result), {"decision", "approval_score", "models", "saved"})
                self.assertFalse(result["saved"])
                self.assertAlmostEqual(result["approval_score"], sum(result["models"].values()) / 2)

    def test_invalid_application_returns_actionable_error(self):
        with self.assertRaises(HTTPError) as failure:
            self.evaluate({**CASES["no_demo_flags_expected"], "Loan_Amount": -1})
        with failure.exception as response:
            self.assertEqual(response.code, 400)
            self.assertIn("Loan_Amount", json.load(response)["error"])
