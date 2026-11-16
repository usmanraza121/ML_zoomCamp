"""Validate the deployed model contract using the real trained artifact."""

import json
from pathlib import Path
import tempfile
import unittest

import joblib
import pandas as pd

from common import PROJECT_DIR, prepare_features
from predict import DEFAULT_MODEL_PATH, create_app


class ReadinessTests(unittest.TestCase):
    def test_missing_model_is_not_healthy(self):
        with tempfile.TemporaryDirectory() as directory:
            client = create_app(Path(directory) / "missing.joblib").test_client()
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertEqual(client.post("/predict", json={}).status_code, 503)


@unittest.skipUnless(DEFAULT_MODEL_PATH.is_file(), "Run python train.py before the integration tests.")
class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()
        cls.artifact = joblib.load(DEFAULT_MODEL_PATH)
        cls.session = json.loads((PROJECT_DIR / "examples" / "session.json").read_text())

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ok")

    def test_api_matches_saved_pipeline_and_threshold(self):
        response = self.client.post("/predict", json=self.session)
        self.assertEqual(response.status_code, 200)
        expected = self.artifact["pipeline"].predict_proba(prepare_features(pd.DataFrame([self.session])))[0, 1]
        self.assertAlmostEqual(response.json["purchase_probability"], expected, places=12)
        self.assertEqual(response.json["threshold"], self.artifact["threshold"])
        self.assertEqual(response.json["purchase_prediction"], expected >= self.artifact["threshold"])

    def test_missing_and_leaking_fields_are_rejected(self):
        missing = dict(self.session)
        del missing["ProductRelated"]
        for payload in [missing, {**self.session, "Revenue": True}, {**self.session, "PageValues": 5.0}]:
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/predict", json=payload).status_code, 400)

    def test_invalid_numbers_types_and_categories(self):
        cases = [("ExitRates", -1), ("BounceRates", 2), ("SpecialDay", float("nan")),
                 ("Administrative_Duration", float("inf")), ("ProductRelated", 1.5),
                 ("Administrative", True), ("ProductRelated_Duration", 10 ** 400),
                 ("ProductRelated_Duration", 1e100), ("Weekend", "false"), ("Browser", "2"),
                 ("Browser", False), ("Month", "Invalid"), ("VisitorType", [])]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                self.assertEqual(self.client.post("/predict", json={**self.session, field: value}).status_code, 400)

    def test_non_object_json(self):
        for payload in [[], None, "session", 1]:
            with self.subTest(payload=payload):
                response = self.client.post("/predict", data=json.dumps(payload), content_type="application/json")
                self.assertEqual(response.status_code, 400)

    def test_malformed_json(self):
        response = self.client.post("/predict", data="{broken", content_type="application/json")
        self.assertEqual(response.status_code, 400)

    def test_content_type(self):
        self.assertEqual(self.client.post("/predict", data="hello").status_code, 415)

    def test_unseen_category_code_has_safe_encoding(self):
        # New positive codes are permitted; the encoder ignores unknown codes.
        response = self.client.post("/predict", json={**self.session, "Browser": 99})
        self.assertEqual(response.status_code, 200)
        self.assertGreaterEqual(response.json["purchase_probability"], 0)
        self.assertLessEqual(response.json["purchase_probability"], 1)

    def test_oversized_body(self):
        self.assertEqual(self.client.post("/predict", data=" " * 20000, content_type="application/json").status_code, 413)


if __name__ == "__main__":
    unittest.main()
