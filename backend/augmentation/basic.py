import numpy as np
import pandas as pd

def aug_gaussian_noise(X, y, categorical_cols, scale=0.01):
    X2 = X.copy()
    for c in X2.columns:
        if c not in categorical_cols:
            std = X2[c].std() or 1.0
            X2[c] += np.random.normal(0, scale * std, len(X2))
    # Clip to [0,1] since we work with normalized data
    X2 = X2.clip(0, 1)
    
    # Reassemble
    if isinstance(y, pd.Series):
        y = y.values
    df_out = X2.copy()
    df_out["Default"] = y
    
    return df_out

def aug_multiplicative_noise(X, y, categorical_cols, sigma=0.02):
    X2 = X.copy()
    for c in X2.columns:
        if c not in categorical_cols:
            X2[c] *= np.random.normal(1.0, sigma, len(X2))
            
    # Clip to [0,1]
    X2 = X2.clip(0, 1)

    if isinstance(y, pd.Series):
        y = y.values
    df_out = X2.copy()
    df_out["Default"] = y
    return df_out

def aug_feature_swap_between_rows(X, y, categorical_cols, frac=0.1):
    X2 = X.copy()
    n = len(X2)
    for _ in range(int(n * frac)):
        i, j = np.random.choice(n, 2, replace=False)
        col = np.random.choice(X2.columns)
        
        # Swap
        val_i = X2.iloc[i][col]
        val_j = X2.iloc[j][col]
        
        X2.iloc[i, X2.columns.get_loc(col)] = val_j
        X2.iloc[j, X2.columns.get_loc(col)] = val_i
        
    if isinstance(y, pd.Series):
        y = y.values
    df_out = X2.copy()
    df_out["Default"] = y
    return df_out

def aug_column_permutation(X, y, categorical_cols, frac=0.2):
    X2 = X.copy()
    cols = np.random.choice(X.columns, int(len(X.columns) * frac), replace=False)
    for c in cols:
        X2[c] = np.random.permutation(X2[c])
        
    if isinstance(y, pd.Series):
        y = y.values
    df_out = X2.copy()
    df_out["Default"] = y
    return df_out

def aug_feature_dropout(X, y, categorical_cols, frac=0.1):
    X2 = X.copy()
    num_cols = [c for c in X.columns if c not in categorical_cols]
    if num_cols:
        drop_cols = np.random.choice(num_cols, int(len(num_cols) * frac), replace=False)
        for c in drop_cols:
            X2[c] = X2[c].median()
            
    if isinstance(y, pd.Series):
        y = y.values
    df_out = X2.copy()
    df_out["Default"] = y
    return df_out

def aug_mixup(X, y, categorical_cols, alpha=0.2):
    X2 = X.copy().reset_index(drop=True)
    idx = np.random.permutation(len(X2))
    Xs = X2.iloc[idx].reset_index(drop=True)
    
    if isinstance(y, pd.Series):
        y = y.values
    y_s = y[idx]

    for c in X2.columns:
        if c in categorical_cols:
            mask = np.random.rand(len(X2)) < 0.5
            X2[c] = np.where(mask, X2[c], Xs[c])
        else:
            lam = np.random.beta(alpha, alpha, len(X2))
            X2[c] = lam * X2[c] + (1 - lam) * Xs[c]

    y_new = np.where(np.random.rand(len(y)) < 0.5, y, y_s)
    
    df_out = X2.copy()
    df_out["Default"] = y_new
    return df_out

def aug_shuffle_rows_within_class(X, y, categorical_cols):
    df = X.copy()
    df["__y__"] = y
    out = []
    for cls, g in df.groupby("__y__"):
        out.append(g.sample(frac=1))
    df2 = pd.concat(out).reset_index(drop=True)
    
    y_out = df2["__y__"].values
    df_out = df2.drop(columns="__y__")
    df_out["Default"] = y_out
    return df_out
