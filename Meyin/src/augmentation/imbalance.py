import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTEENN
from sklearn.preprocessing import OrdinalEncoder
from src.config.settings import SEED

def aug_random_oversample_with_replacement(X, y, categorical_cols):
    df = X.copy()
    df["__y__"] = y
    max_c = df["__y__"].value_counts().max()
    out = []
    for cls, g in df.groupby("__y__"):
        out.append(g.sample(max_c, replace=True, random_state=SEED))
    df2 = pd.concat(out).sample(frac=1)
    return df2.drop(columns="__y__"), df2["__y__"].values

def _encode(X, categorical_cols):
    enc = OrdinalEncoder()
    X2 = X.copy()
    X2[categorical_cols] = enc.fit_transform(X2[categorical_cols])
    return X2

def aug_smote(X, y, categorical_cols):
    X2 = _encode(X, categorical_cols) if categorical_cols else X
    Xr, yr = SMOTE(random_state=SEED).fit_resample(X2, y)
    return pd.DataFrame(Xr, columns=X.columns), yr

def aug_adasyn(X, y, categorical_cols):
    X2 = _encode(X, categorical_cols) if categorical_cols else X
    Xr, yr = ADASYN(random_state=SEED).fit_resample(X2, y)
    return pd.DataFrame(Xr, columns=X.columns), yr

def aug_borderline_smote(X, y, categorical_cols):
    X2 = _encode(X, categorical_cols) if categorical_cols else X
    Xr, yr = BorderlineSMOTE(random_state=SEED).fit_resample(X2, y)
    return pd.DataFrame(Xr, columns=X.columns), yr

def aug_smote_enn(X, y, categorical_cols):
    X2 = _encode(X, categorical_cols) if categorical_cols else X
    Xr, yr = SMOTEENN(random_state=SEED).fit_resample(X2, y)
    return pd.DataFrame(Xr, columns=X.columns), yr
