import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier

class SDQIExplainer:
    def __init__(self, real_df: pd.DataFrame, synth_df: pd.DataFrame, target_col: str = "Default"):
        self.real_df = real_df
        self.synth_df = synth_df
        self.target_col = target_col
        self.explanation = {}
        
    # ... existing explain method ...

    def explain(self, scores: dict):
        """
        Generates explanations for Fidelity, Utility, and Privacy.
        """
        self.explanation["scores"] = scores
        
        # 1. Fidelity Explanation (KS Test)
        # Identify features with highest KS statistic (most different)
        ks_dict = {}
        common_cols = [c for c in self.real_df.columns if c != self.target_col]
        
        for col in common_cols:
            if pd.api.types.is_numeric_dtype(self.real_df[col]):
                stat, _ = ks_2samp(self.real_df[col], self.synth_df[col])
                ks_dict[col] = stat
                
        # Sort by KS stat descending
        sorted_ks = sorted(ks_dict.items(), key=lambda x: x[1], reverse=True)
        top_diff_features = sorted_ks[:3]
        
        fidelity_text = f"Fidelity Score: {scores['fidelity']:.2f}. "
        if top_diff_features:
            params = ", ".join([f"{f} (KS={s:.2f})" for f, s in top_diff_features])
            fidelity_text += f"The distribution of these features differs most from real data: {params}. "
        else:
            fidelity_text += "Feature distributions are well conserved. "
            
        self.explanation["fidelity_analysis"] = fidelity_text
        
        # 2. Utility Explanation (Feature Importance)
        try:
            X_synth = self.synth_df.drop(columns=[self.target_col])
            y_synth = self.synth_df[self.target_col]
            # Simple check if meaningful training is possible
            if len(y_synth.unique()) > 1:
                clf = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=5)
                clf.fit(X_synth, y_synth)
                
                importances = clf.feature_importances_
                indices = np.argsort(importances)[::-1]
                top_features = [X_synth.columns[i] for i in indices[:3]]
                
                utility_text = f"Utility Score: {scores['utility']:.2f}. "
                utility_text += f"Synthetic model key drivers: {', '.join(top_features)}. "
                if scores['utility'] < 0.5:
                    utility_text += "Model generalization is poor."
                else:
                    utility_text += "Model generalizes reasonably well."
            else:
                utility_text = "Utility explanation skipped (single class in synthetic data)."
                
            self.explanation["utility_analysis"] = utility_text
        except Exception as e:
            self.explanation["utility_analysis"] = f"Could not generate utility explanation: {str(e)}"
            
        # 3. Privacy Explanation
        privacy_text = f"Privacy Score: {scores['privacy']:.2f}. "
        if scores['privacy'] < 0.4:
            privacy_text += "High risk of leakage (close to real records). "
        elif scores['privacy'] > 0.7:
             privacy_text += "Strong privacy preservation. "
        else:
             privacy_text += "Moderate privacy. "
             
        self.explanation["privacy_analysis"] = privacy_text
        
        # Summary
        self.explanation["summary"] = (
            f"Overall SDQI: {scores['sdqi']:.2f}. "
            f"{fidelity_text} {utility_text} {privacy_text}"
        )
        
        return self.explanation

def generate_explanations(real_df, synth_df, scores, algorithm_name, target_col="Default"):
    explainer = SDQIExplainer(real_df, synth_df, target_col)
    return explainer.explain(scores)

def generate_final_report(results: dict, best_algo: str) -> dict:
    """
    Generates a comparative summary and reason for the best choice.
    """
    if not results:
        return {"error": "No results to report"}
        
    best_res = results.get(best_algo)
    if not best_res:
         return {"error": f"Best algorithm {best_algo} not found in results"}
         
    scores = best_res["scores"]
    
    # Analyze strengths of best algo
    reasons = []
    if scores["fidelity"] > 0.8:
        reasons.append("strong distributional fidelity")
    elif scores["fidelity"] > 0.6:
        reasons.append("acceptable fidelity")
        
    if scores["utility"] > 0.7:
        reasons.append("excellent utility")
    elif scores["utility"] > 0.5:
        reasons.append("good utility")
        
    if scores["privacy"] > 0.7:
        reasons.append("high privacy")
    elif scores["privacy"] > 0.5:
        reasons.append("balanced privacy")
        
    reason_str = ", ".join(reasons)
    
    conclusion = (
        f"{best_algo} achieved the highest SDQI ({scores['sdqi']:.3f}). "
        f"It demonstrates {reason_str}. "
        "Compared to others, it offers the best balance of quality, utility, and privacy."
    )
    
    return {
        "best_augmentation": best_algo,
        "reasoning": conclusion,
        "detailed_comparison": "See table data for full comparison."
    }
