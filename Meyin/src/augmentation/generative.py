import pandas as pd
import numpy as np
#from sdv.tabular import GaussianCopula
#from ctgan import CTGANSynthesizer

def aug_kde_sampling_per_class(X, y, categorical_cols):
    df = X.copy()
    df["__y__"] = y
    samples = []
    for cls, g in df.groupby("__y__"):
        n = len(g)
        s = g.sample(n, replace=True)
        samples.append(s)
    df2 = pd.concat(samples).sample(frac=1)
    return df2.drop(columns="__y__"), df2["__y__"].values

#def aug_ctgan(X, y, categorical_cols):
    #df = X.copy()
    #df["__y__"] = y
    #model = CTGANSynthesizer(epochs=50)
    #model.fit(df, discrete_columns=categorical_cols + ["__y__"])
    #samp = model.sample(len(df))
    #return samp.drop(columns="__y__"), samp["__y__"].values

#def aug_sdv_gaussiancopula(X, y, categorical_cols):
   # df = X.copy()
  #  df["__y__"] = y
   # model = GaussianCopula()
    #model.fit(df)
    #samp = model.sample(len(df))
    #return samp.drop(columns="__y__"), samp["__y__"].values
