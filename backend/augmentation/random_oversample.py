import pandas as pd
from imblearn.over_sampling import RandomOverSampler

def augment_random_oversample(df: pd.DataFrame, target_col: str = "Default") -> pd.DataFrame:
    """
    Applies Random Oversampling to balance the dataset.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
        
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    ros = RandomOverSampler(random_state=42)
    X_res, y_res = ros.fit_resample(X, y)
    
    df_res = pd.concat([X_res, y_res], axis=1)
    return df_res
