import pandas as pd
import numpy as np

def augment_gaussian_noise(df: pd.DataFrame, target_col: str = "Default", noise_level: float = 0.05) -> pd.DataFrame:
    """
    Applies Gaussian Noise Augmentation.
    Adds random noise to features while keeping target same.
    Generates a synthetic dataset of same size as original (or 2x if we append).
    Prompt says: "Produce an independent synthetic dataset". 
    Usually Augmentation = Real + Synthetic.
    For SDQI evaluation, we typically evaluate the "Synthetic Data" itself.
    
    We will generate a NEW synthetic dataset by creating copies and adding noise.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
        
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Generate synthetic samples (e.g., 1x original size)
    noise = np.random.normal(0, noise_level, X.shape)
    X_synth = X + noise
    
    # Clip if we normalized to [0,1]
    # But checking if we should clip. Preprocessing scaled to [0,1].
    # Noise might take it out of bound. Let's clip to be safe for 1-NN and consistent with real.
    X_synth = X_synth.clip(0, 1)
    
    df_synth = X_synth.copy()
    df_synth[target_col] = y.values
    
    return df_synth
