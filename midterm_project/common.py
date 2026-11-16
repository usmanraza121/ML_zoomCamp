"""Shared data preparation so notebook, training, and API use the same features."""

from pathlib import Path
import math
from numbers import Real

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "online_shoppers_intention.csv"
RANDOM_STATE = 42
TARGET = "Revenue"
NUMERIC_FEATURES = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "SpecialDay",
]
CATEGORICAL_FEATURES = [
    "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
    "VisitorType", "Weekend",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CODE_FEATURES = ["OperatingSystems", "Browser", "Region", "TrafficType"]
COUNT_FEATURES = ["Administrative", "Informational", "ProductRelated"]
MONTHS = {"Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"}
VISITOR_TYPES = {"New_Visitor", "Returning_Visitor", "Other"}


def load_data(path=DATA_PATH):
    """Read UCI CSV; remove repeated predictor rows before splitting.

    Predictor-identical rows must not appear in both train and test. If identical
    predictors have conflicting labels, fail for investigation rather than silently
    choosing a label. PageValues is deliberately excluded from this comparison.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Run python download_data.py first.")
    df = pd.read_csv(path)
    required = set(FEATURES + [TARGET])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {sorted(missing)}")
    labels = df[TARGET].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
    if labels.isna().any():
        raise ValueError("Revenue must contain only True/False or 1/0 labels.")
    df[TARGET] = labels.astype(int)
    conflicts = df.groupby(FEATURES, dropna=False)[TARGET].nunique()
    if (conflicts > 1).any():
        raise ValueError("Identical predictor rows have conflicting labels; investigate before splitting.")
    return df.drop_duplicates(subset=FEATURES).reset_index(drop=True)


def prepare_features(df):
    """Select features and turn coded categories into strings consistently."""
    features = df.loc[:, FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].map(
            lambda value: str(value) if pd.notna(value) else float("nan")
        )
    return features


def split_data(df):
    """Make fixed stratified 60/20/20 splits before fitting preprocessing."""
    X = prepare_features(df)
    y = df[TARGET]
    X_full_train, X_test, y_full_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_full_train, y_full_train, test_size=0.25,
        random_state=RANDOM_STATE, stratify=y_full_train,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_pipeline(estimator, scale_numeric=False):
    """Fit imputation, optional scaling, and encoding inside each CV fold."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    preprocess = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def validate_session(payload):
    """Validate one JSON session. Missing or unexpected fields are errors."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object containing one session.")
    missing = set(FEATURES) - set(payload)
    unexpected = set(payload) - set(FEATURES)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(sorted(missing))}")
        if unexpected:
            details.append(f"unexpected fields: {', '.join(sorted(unexpected))}")
        raise ValueError("; ".join(details))
    session = dict(payload)
    for column in NUMERIC_FEATURES:
        value = session[column]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{column} must be a finite JSON number.")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"{column} must be a finite JSON number.")
        if value < 0:
            raise ValueError(f"{column} must be non-negative.")
        if column in COUNT_FEATURES and int(value) != value:
            raise ValueError(f"{column} must be a whole number.")
        if column in {"BounceRates", "ExitRates", "SpecialDay"} and value > 1:
            raise ValueError(f"{column} must be between 0 and 1.")
    for column in CODE_FEATURES:
        value = session[column]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{column} must be a positive integer category code.")
    if not isinstance(session["Month"], str) or session["Month"] not in MONTHS:
        raise ValueError("Month must be a UCI month label, e.g. 'Nov' or 'June'.")
    if not isinstance(session["VisitorType"], str) or session["VisitorType"] not in VISITOR_TYPES:
        raise ValueError("VisitorType must be New_Visitor, Returning_Visitor, or Other.")
    if not isinstance(session["Weekend"], bool):
        raise ValueError("Weekend must be a JSON boolean (true or false).")
    return session

