import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

def compute_fidelity(real_df: pd.DataFrame, synth_df: pd.DataFrame) -> float:
    """
    Computes Fidelity using the Kolmogorov-Smirnov (KS) test per feature.
    Fidelity = mean(1 - KS statistic)
    
    Args:
        real_df: Real dataset (pandas DataFrame)
        synth_df: Synthetic dataset (pandas DataFrame)
        
    Returns:
        float: Fidelity score (0 to 1)
    """
    ks_stats = []
    
    # Iterate over all common columns
    common_cols = [c for c in real_df.columns if c in synth_df.columns]
    
    for col in common_cols:
        # Check if numeric
        if pd.api.types.is_numeric_dtype(real_df[col]) and pd.api.types.is_numeric_dtype(synth_df[col]):
            stat, _ = ks_2samp(real_df[col], synth_df[col])
            ks_stats.append(stat)
        else:
            # For categorical, we could conceptually use TVD or similar, but KS is requested.
            # We can treat encoded categorical data as numeric for KS or skip.
            # Given the prompt says "KS-Test based", usually applied to continuous.
            # If purely categorical, KS might not be ideal but we stick to the prompt: "KS-Test per feature".
            # We will assume data is preprocessed/encoded or we treat it as numeric.
            pass
            
    if not ks_stats:
        return 0.0
        
    mean_ks = np.mean(ks_stats)
    fidelity = 1.0 - mean_ks
    return float(fidelity)
