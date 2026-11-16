"""Checks for data leakage and reproducible preprocessing."""

import unittest

import pandas as pd
from sklearn.dummy import DummyClassifier

from common import DATA_PATH, FEATURES, load_data, make_pipeline, prepare_features, split_data


@unittest.skipUnless(DATA_PATH.is_file(), "Run python download_data.py first.")
class DataTests(unittest.TestCase):
    def test_no_identical_predictors_cross_split_boundaries(self):
        df = load_data()
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
        fingerprints = [set(pd.util.hash_pandas_object(X, index=False)) for X in (X_train, X_val, X_test)]
        self.assertFalse(fingerprints[0] & fingerprints[1])
        self.assertFalse(fingerprints[0] & fingerprints[2])
        self.assertFalse(fingerprints[1] & fingerprints[2])
        self.assertEqual(sum(map(len, (y_train, y_val, y_test))), len(df))
        for y in (y_train, y_val, y_test):
            self.assertAlmostEqual(y.mean(), df.Revenue.mean(), delta=0.002)

    def test_preprocessing_fits_training_vocabulary_only(self):
        df = load_data().iloc[:20].copy()
        df["Browser"] = 1
        X = prepare_features(df)
        pipeline = make_pipeline(DummyClassifier())
        pipeline.fit(X, df.Revenue)
        altered = df.iloc[:1].copy()
        altered["Browser"] = 999
        before = pipeline.named_steps["preprocess"].get_feature_names_out().copy()
        transformed = pipeline.named_steps["preprocess"].transform(prepare_features(altered))
        after = pipeline.named_steps["preprocess"].get_feature_names_out()
        self.assertEqual(list(before), list(after))
        self.assertEqual(transformed.shape[1], len(before))
        self.assertFalse(any("Browser_999" in name for name in after))
        self.assertNotIn("PageValues", FEATURES)
        self.assertNotIn("Revenue", FEATURES)


if __name__ == "__main__":
    unittest.main()
