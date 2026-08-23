from __future__ import annotations
import pandas as pd


def explain_tree_model(model, X: pd.DataFrame, max_samples: int = 150):
    """Return a SHAP Explanation when SHAP supports the fitted pipeline."""
    import shap

    transformed = model.named_steps["preprocess"].transform(X.iloc[:max_samples])
    estimator = model.named_steps["model"]
    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    explainer = shap.TreeExplainer(estimator)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[1]
    return shap.Explanation(
        values=values,
        data=transformed,
        feature_names=feature_names,
    )
