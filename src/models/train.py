from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, precision_score,
    recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_model(name: str, numeric: list[str], categorical: list[str]) -> Pipeline:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])
    if name == "logistic_regression":
        clf = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)
    elif name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=250, min_samples_leaf=3, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    elif name == "hist_gradient_boosting":
        # HistGradientBoosting does not accept sparse matrices, so use one-hot
        # dense output for this estimator.
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        pre = ColumnTransformer([
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ])
        clf = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
            random_state=42
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("preprocess", pre), ("model", clf)])


def train_experiments(df: pd.DataFrame, feature_sets: dict[str, list[str]], model_dir: str = "models"):
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    y = (df["intervention_required"] == 1).astype(int)
    rows = []

    train_ids, test_ids = train_test_split(
        df["shipment_id"].unique(),
        test_size=0.25,
        random_state=42,
        stratify=df.groupby("shipment_id")["intervention_required"].max().reindex(
            df["shipment_id"].unique()
        ),
    )
    train_ids, test_ids = set(train_ids), set(test_ids)

    for set_name, features in feature_sets.items():
        X = df[features].copy()
        X_train = X[df["shipment_id"].isin(train_ids)] if "shipment_id" in X else None
        # Build X from the original df because shipment_id is not a model feature.
        X_train = df.loc[df["shipment_id"].isin(train_ids), features]
        X_test = df.loc[df["shipment_id"].isin(test_ids), features]
        y_train = y[df["shipment_id"].isin(train_ids)]
        y_test = y[df["shipment_id"].isin(test_ids)]

        categorical = [c for c in features if df[c].dtype == "object"]
        numeric = [c for c in features if c not in categorical]

        for model_name in ("logistic_regression", "random_forest", "hist_gradient_boosting"):
            pipe = build_model(model_name, numeric, categorical)
            pipe.fit(X_train, y_train)
            prob = pipe.predict_proba(X_test)[:, 1]
            pred = (prob >= 0.5).astype(int)

            rows.append({
                "feature_set": set_name,
                "model": model_name,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "f1": f1_score(y_test, pred, zero_division=0),
                "roc_auc": roc_auc_score(y_test, prob),
                "pr_auc": average_precision_score(y_test, prob),
            })

            path = model_dir / f"{set_name}__{model_name}.joblib"
            joblib.dump(pipe, path)

    split = pd.DataFrame({
        "shipment_id": list(train_ids) + list(test_ids),
        "split": ["train"] * len(train_ids) + ["test"] * len(test_ids),
    })
    split.to_csv(model_dir / "shipment_split.csv", index=False)
    return pd.DataFrame(rows)
