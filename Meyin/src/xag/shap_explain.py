import shap
import pandas as pd
import numpy as np

def shap_importance(model_pipeline, X_train, feature_names):
    """
    SHAP on RandomForest inside pipeline.
    Uses transformed feature space.
    """
    pre = model_pipeline.named_steps["pre"]
    clf = model_pipeline.named_steps["clf"]

    X_trans = pre.transform(X_train)

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_trans)

    # For binary/multi-class
    if isinstance(shap_values, list):
        shap_values = np.mean(np.abs(shap_values), axis=0)
    else:
        shap_values = np.abs(shap_values)

    importance = shap_values.mean(axis=0)

    return pd.DataFrame({
        "feature": feature_names,
        "importance": importance
    }).sort_values(by="importance", ascending=False)
