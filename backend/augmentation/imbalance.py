import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTEENN
from sklearn.preprocessing import OrdinalEncoder

SEED = 42

def aug_random_oversample_with_replacement(X, y, categorical_cols):
    df = X.copy()
    df["__y__"] = y
    max_c = df["__y__"].value_counts().max()
    out = []
    for cls, g in df.groupby("__y__"):
        out.append(g.sample(max_c, replace=True, random_state=SEED))
    df2 = pd.concat(out).sample(frac=1)
    
    y_out = df2["__y__"].values
    df_out = df2.drop(columns="__y__")
    df_out["Default"] = y_out
    return df_out

def _encode(X, categorical_cols):
    # If no cat cols, return
    if not categorical_cols:
        return X
        
    # Since we already LabelEncoded in preprocessing, this might be redundant or dangerous if we encode twice.
    # The 'preprocessing.py' does everything. 
    # If X comes in as all numeric (from our preprocessing), we don't need to re-encode.
    # We will assume X is ready for SMOTE.
    return X

def aug_smote(X, y, categorical_cols):
    min_samples = pd.Series(y).value_counts().min()
    k = 5
    if min_samples < k + 1:
        k = max(1, min_samples - 1)
        
    sm = SMOTE(k_neighbors=k, random_state=SEED)
    X_res, y_res = sm.fit_resample(X, y)
    
    df_res = pd.DataFrame(X_res, columns=X.columns)
    df_res["Default"] = y_res
    return df_res

def aug_adasyn(X, y, categorical_cols):
    try:
        min_samples = pd.Series(y).value_counts().min()
        k = 5
        if min_samples < k + 1:
            k = max(1, min_samples - 1)
            
        ada = ADASYN(n_neighbors=k, random_state=SEED)
        X_res, y_res = ada.fit_resample(X, y)
        
        df_res = pd.DataFrame(X_res, columns=X.columns)
        df_res["Default"] = y_res
        return df_res
    except:
        return aug_smote(X, y, categorical_cols)

def aug_borderline_smote(X, y, categorical_cols):
    try:
        min_samples = pd.Series(y).value_counts().min()
        k = 5
        if min_samples < k + 1:
            k = max(1, min_samples - 1)
            
        bl = BorderlineSMOTE(k_neighbors=k, random_state=SEED)
        X_res, y_res = bl.fit_resample(X, y)
        
        df_res = pd.DataFrame(X_res, columns=X.columns)
        df_res["Default"] = y_res
        return df_res
    except:
         return aug_smote(X, y, categorical_cols)

def aug_smote_enn(X, y, categorical_cols):
    try:
        # SMOTE part needs neighbors check too? SMOTEENN uses SMOTE inside.
        # But 'sampling_strategy' defaults to auto.
        sme = SMOTEENN(random_state=SEED)
        X_res, y_res = sme.fit_resample(X, y)
        
        df_res = pd.DataFrame(X_res, columns=X.columns)
        df_res["Default"] = y_res
        return df_res
    except:
        return aug_smote(X, y, categorical_cols)
