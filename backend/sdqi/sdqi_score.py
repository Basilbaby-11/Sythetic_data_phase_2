def compute_sdqi_score(fidelity: float, utility: float, privacy: float) -> float:
    """
    Computes the final SDQI score.
    SDQI = 0.4 * Fidelity + 0.4 * Utility + 0.2 * Privacy
    
    Args:
        fidelity: Fidelity score (0-1)
        utility: Utility score (0-1)
        privacy: Privacy score (0-1)
        
    Returns:
        float: SDQI score
    """
    return 0.4 * fidelity + 0.4 * utility + 0.2 * privacy
