import pandas as pd

def infer_categorical_columns(df: pd.DataFrame, label_col: str):
    cats = [c for c in df.columns if c != label_col and (
        df[c].dtype == 'object' or str(df[c].dtype).startswith('category')
    )]
    for c in df.columns:
        if c == label_col or c in cats:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 10:
            cats.append(c)
    return sorted(set(cats))
