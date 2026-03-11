import pandas as pd
from imblearn.over_sampling import SMOTE

def augment_smote(df: pd.DataFrame, target_col: str = "Default") -> pd.DataFrame:
    """
    Applies SMOTE (Synthetic Minority Over-sampling Technique).
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
        
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # SMOTE requires at least k neighbors (default 5). If class size < 6, might fail.
    # We assume 'final year project' data is sufficient or we handle minimal logic.
    # Ideally checking k_neighbors vs min_samples.
    k = 5
    min_samples = y.value_counts().min()
    if min_samples < k + 1:
        k = max(1, min_samples - 1)
    
    smote = SMOTE(k_neighbors=k, random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    
    df_res = pd.concat([X_res, y_res], axis=1)
    return df_res
