import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

def compute_privacy(real_df: pd.DataFrame, synth_df: pd.DataFrame) -> float:
    """
    Computes Privacy using Nearest Neighbor (1-NN) distance between synthetic and real records.
    Higher distance means better privacy (less leakage).
    Returns a normalized privacy preservation score.
    
    Args:
        real_df: Real dataset.
        synth_df: Synthetic dataset.
        
    Returns:
        float: Privacy score (0 to 1).
    """
    # Prompt: "Uses 1-NN distance between synthetic and real records"
    # "Normalized privacy preservation score"
    
    # Ensure numerical
    # We assume X is already encoded/numerical from preprocessing
    
    # Downsample if too large for NN speed, but for "final year project" we might want accuracy.
    # Let's stick to full data unless huge.
    
    # Fit NN on Real Data
    # Find for each synth point, the closest real point (Distance to Closest Record - DCR)
    
    # We need to scale data to ensure fair distance calc
    scaler = MinMaxScaler()
    
    # Fit on combined to ensure same scale
    combined = pd.concat([real_df, synth_df], axis=0)
    scaler.fit(combined)
    
    real_scaled = scaler.transform(real_df)
    synth_scaled = scaler.transform(synth_df)
    
    nbrs = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(real_scaled)
    distances, _ = nbrs.kneighbors(synth_scaled)
    
    # distances contains the distance to the nearest real neighbor for each synthetic point
    dcr = distances.flatten()
    
    # "Normalized privacy preservation score"
    # A simple normalization is 1 - exp(-dcr) or just min/max scaling.
    # Or, if we consider that if DCR is 0, privacy is 0 (leakage).
    # If DCR is large, privacy is 1.
    # Let's normalize by sqrt(d) where d is number of features, as max Euclidean distance in unit hypercube is sqrt(d).
    # Or just average DCR.
    
    # Let's use a sigmoid or similar to bound it [0, 1] if logic isn't strictly defined.
    # "Normalized" usually implies some bounds.
    # Let's use: score = mean(min(dcr, 1.0)) since we MinMaxScaled variables.
    # Or simply: privacy = mean(dcr) / sqrt(n_features) * scaling_factor
    
    # Re-reading prompt: "Normalized privacy preservation score"
    # I will assume Average DCR, clipped at a reasonable conceptual max or simply normalized by sqrt(features).
    
    n_features = real_df.shape[1]
    max_dist = np.sqrt(n_features) # Max possible distance in MinMaxScaled[0,1] space
    
    avg_dcr = np.mean(dcr)
    
    # Normalize
    privacy_score = avg_dcr / max_dist if max_dist > 0 else 0
    
    # Clip just in case
    privacy_score = min(max(privacy_score, 0.0), 1.0)
    
    # To make it "fair" relative to the expectation of random noise?
    # But simple normalization is likely sufficient.
    
    return float(privacy_score)
