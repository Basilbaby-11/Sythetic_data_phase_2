import pandas as pd
from imblearn.over_sampling import ADASYN
import warnings

def augment_adasyn(df: pd.DataFrame, target_col: str = "Default") -> pd.DataFrame:
    """
    Applies ADASYN (Adaptive Synthetic Sampling Approach).
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
        
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    try:
        # ADASYN can be unstable if distribution is tricky or very few samples
        min_samples = y.value_counts().min()
        n_neighbors = 5
        if min_samples < n_neighbors + 1:
             n_neighbors = max(1, min_samples - 1)
             
        adasyn = ADASYN(n_neighbors=n_neighbors, random_state=42)
        X_res, y_res = adasyn.fit_resample(X, y)
        
        df_res = pd.concat([X_res, y_res], axis=1)
        return df_res
    except Exception as e:
        # Fallback to SMOTE if ADASYN fails (common issue in small datasets)
        print(f"ADASYN failed, falling back to SMOTE: {e}")
        from .smote import augment_smote
        return augment_smote(df, target_col)
