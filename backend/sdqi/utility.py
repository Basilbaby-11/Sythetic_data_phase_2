import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

def compute_utility(real_df: pd.DataFrame, synth_df: pd.DataFrame, target_col: str = "Default") -> float:
    """
    Computes Utility by training a RandomForest on synthetic data and testing on real data.
    Metric: F1-score.
    
    Args:
        real_df: Real dataset used for testing.
        synth_df: Synthetic dataset used for training.
        target_col: Name of the target column.
        
    Returns:
        float: Utility score (F1-score)
    """
    if target_col not in real_df.columns or target_col not in synth_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in datasets.")
    
    # Prepare Train (Synthetic)
    X_train = synth_df.drop(columns=[target_col])
    y_train = synth_df[target_col]
    
    # Prepare Test (Real)
    # We use the whole real dataset for testing to see how well the synthetic model generalizes to real distribution
    # Or typically, split real into Train/Test, and compare Model(Real_Train) vs Model(Synth_Train) on Real_Test.
    # The prompt says: "Train RandomForest on synthetic data -> Test on real data -> Metric: F1-score"
    X_test = real_df.drop(columns=[target_col])
    y_test = real_df[target_col]
    
    # Train Model
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Predict on Real
    y_pred = clf.predict(X_test)
    
    # Compute F1 (Weighted to handle potential imbalance in target, or binary? Prompt implies binary "Default")
    # Using 'weighted' or 'macro' is safer for general cases, but if binary 'binary' is default.
    # We'll use 'macro' to be robust to multiclass, or check if binary.
    # Let's use 'weighted' to be safe for imbalance.
    utility = f1_score(y_test, y_pred, average='weighted')
    
    return float(utility)
