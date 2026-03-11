def split_features_label(df, label_col):
    X = df.drop(columns=[label_col])
    y = df[label_col].values
    return X, y
