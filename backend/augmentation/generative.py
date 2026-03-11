import pandas as pd
import numpy as np

def aug_kde_sampling_per_class(X, y, categorical_cols):
    df = X.copy()
    df["__y__"] = y
    samples = []
    
    # Simple sampling with replacement as placeholder for KDE behavior 
    # since full KDE on high dim data is complex and prone to errors without specific libraries.
    # The source code shown in Step 82 was:
    # for cls, g in df.groupby("__y__"):
    #     n = len(g)
    #     s = g.sample(n, replace=True)
    #     samples.append(s)
    # This acts like bootstrap resampling.
    
    for cls, g in df.groupby("__y__"):
        n = len(g)
        s = g.sample(n, replace=True)
        samples.append(s)
    df2 = pd.concat(samples).sample(frac=1)
    
    y_out = df2["__y__"].values
    df_out = df2.drop(columns="__y__")
    df_out["Default"] = y_out
    return df_out
