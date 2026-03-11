import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from src.preprocessing.split import split_features_label
from src.preprocessing.pipeline import build_model_pipeline
from src.augmentation.registry import AUGS
from src.config.settings import SEED
from src.xag.permutation import permutation_importance_df
from src.xag.report import generate_xag_report


def generate_and_evaluate(df, label_col, categorical_cols, output_path):
    X, y = split_features_label(df, label_col)

    X_hold, X_test, y_hold, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    best_score, best_df, best_name = -1, None, None

    for name, aug in AUGS.items():
        X_aug, y_aug = aug(X, y, categorical_cols)
        pipe = build_model_pipeline(X_aug, categorical_cols)
        pipe.fit(X_aug, y_aug)
        preds = pipe.predict(X_test)
        f1 = f1_score(y_test, preds, average="macro")
        acc = accuracy_score(y_test, preds)
        score = f1 + 1e-6 * acc

        if score > best_score:
            best_score = score
            best_name = name
            best_df = X_aug.copy()
            best_df[label_col] = y_aug

    best_df.to_csv(output_path, index=False)
    print("Best augmentation:", best_name)

    print("\nRunning XAG (Explainable AI)...")

    pipe = build_model_pipeline(best_df.drop(columns=[label_col]), categorical_cols)
    pipe.fit(best_df.drop(columns=[label_col]), best_df[label_col])

    # Holdout evaluation data
    X_test_hold = X_test
    y_test_hold = y_test

    # Get final feature names after preprocessing
    pre = pipe.named_steps["pre"]
    feature_names = pre.get_feature_names_out()

    perm_df = permutation_importance_df(
        pipe,
        X_test_hold,
        y_test_hold,
        
    )

    explanations = generate_xag_report(perm_df)

    print("\nTop Important Features:")
    print(perm_df.head(10).to_string(index=True))

    print("\nXAG Explanation:")
    for e in explanations:
        print("-", e)
