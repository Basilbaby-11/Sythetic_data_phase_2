from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from src.config.settings import SEED

def build_model_pipeline(X, categorical_cols):
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))

    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ])

    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=SEED,
        n_jobs=-1
    )

    return Pipeline([
        ("pre", preprocessor),
        ("clf", clf)
    ])
