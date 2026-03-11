import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder,  MinMaxScaler
from sklearn.impute import SimpleImputer

def preprocess_dataset(df: pd.DataFrame, target_col: str = "Default") -> pd.DataFrame:
    """
    Preprocesses the dataset:
    1. Handles missing values (Mean for numeric, Mode for categorical).
    2. Encodes categorical features (LabelEncoding).
    3. Normalizes numeric features (MinMax to [0,1] for Privacy/KS consistency).
    4. Preserves target column integrity.
    
    Args:
        df: Raw DataFrame.
        target_col: Name of the target column.
        
    Returns:
        pd.DataFrame: Preprocessed DataFrame.
    """
    df = df.copy()
    
    # Separate Target
    if target_col in df.columns:
        y = df[target_col]
        X = df.drop(columns=[target_col])
    else:
        # If target not found, assume last column or handle error? 
        # For now assume provided correct name or last column
        y = df.iloc[:, -1]
        X = df.iloc[:, :-1]
        
    # Identify Column Types
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns
    
    # 1. Handle Missing Values
    # Numeric -> Mean
    if len(numeric_cols) > 0:
        imputer_num = SimpleImputer(strategy='mean')
        X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])
        
    # Categorical -> Mode (Most Frequent)
    if len(categorical_cols) > 0:
        imputer_cat = SimpleImputer(strategy='most_frequent')
        X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])
    
    # 2. Encode Categorical Features
    # Using LabelEncoder to keep dimensionality same (better for 1-NN and simple tree models)
    # OneHot might explode dimensionality
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
        
    # 3. Normalize/Scale Numeric
    # Useful for 1-NN Privacy metric and KS-test consistency
    # We apply MinMax to [0,1]
    if len(X.columns) > 0:
        scaler = MinMaxScaler()
        X[X.columns] = scaler.fit_transform(X)
        
    # Reassemble
    X[target_col] = y.values
    
    # Ensure target is also clean (drop NaNs in target?)
    X = X.dropna(subset=[target_col])
    
    # Encode target if it's categorical
    if not pd.api.types.is_numeric_dtype(X[target_col]):
        le_target = LabelEncoder()
        X[target_col] = le_target.fit_transform(X[target_col])
        
    return X
