import pandas as pd
from sklearn.inspection import permutation_importance

def permutation_importance_df(model_pipeline, X_test, y_test):
    """
    Column-level permutation importance (pipeline-safe).
    """

    r = permutation_importance(
        model_pipeline,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    df = pd.DataFrame({
        "feature": X_test.columns,
        "importance": r.importances_mean
    })

    df = df.sort_values(by="importance", ascending=False)
    df = df.reset_index(drop=True)

    return df
