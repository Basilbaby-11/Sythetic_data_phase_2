import shutil
import pandas as pd
import numpy as np
import os
import uvicorn
import json
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from concurrent.futures import ThreadPoolExecutor

# Local Modules
from backend.utils.preprocessing import preprocess_dataset
from backend.sdqi.fidelity import compute_fidelity
from backend.sdqi.utility import compute_utility
from backend.sdqi.privacy import compute_privacy
from backend.sdqi.sdqi_score import compute_sdqi_score
from backend.xai.xai_explanations import generate_explanations, generate_final_report
from backend.augmentation.registry import AUGS
from sklearn.ensemble import RandomForestClassifier

app = FastAPI(title="SDQI Augmentation Evaluation Framework")

# Create output directories
os.makedirs("outputs/augmented_data", exist_ok=True)

TARGET_COL = "Default"

def run_evaluation(algo_name, aug_func, real_df_processed, target_col):
    """
    Worker function to run augmentation and evaluation for a single algorithm.
    """
    try:
        # Augment
        synth_df = aug_func(real_df_processed, target_col.values if hasattr(target_col, 'values') else target_col, [])
        
        # Save output CSV
        output_path = f"outputs/augmented_data/{algo_name}.csv"
        synth_df.to_csv(output_path, index=False)
        
        # Evaluate
        fid = compute_fidelity(real_df_processed, synth_df)
        util = compute_utility(real_df_processed, synth_df, "Default") # augmentations set target to "Default"
        priv = compute_privacy(real_df_processed, synth_df)
        sdqi = compute_sdqi_score(fid, util, priv)
        
        scores = {
            "fidelity": fid,
            "utility": util,
            "privacy": priv,
            "sdqi": sdqi,
            "augmentation_name": algo_name
        }
        
        # Explain
        explanation = generate_explanations(real_df_processed, synth_df, scores, algo_name, "Default")
        
        return {
            "algorithm": algo_name,
            "scores": scores,
            "explanation": explanation,
            "success": True
        }
        
    except Exception as e:
        print(f"Error in {algo_name}: {e}")
        return {
            "algorithm": algo_name,
            "error": str(e),
            "success": False
        }

@app.post("/evaluate")
async def evaluate_dataset(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed.")
    
    try:
        # Save temp file
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Read Data
        df = pd.read_csv(temp_path)
        
        # Detect Target
        target_c = TARGET_COL
        if TARGET_COL not in df.columns:
            target_c = df.columns[-1]
            
        # Feature Summary Calculation (Before Preprocessing for types, After for importance?)
        # Let's do it on raw df for types, but maybe after cleaning for cleaner data.
        # "Feature names, Feature types, Target column"

        # Split features and target
        X_temp = df.drop(columns=[target_c])
        y_temp = df[target_c]

        # Train simple model
        model = RandomForestClassifier()
        model.fit(X_temp, y_temp)

        # Calculate feature importance
        importance = model.feature_importances_

        feature_importance = dict(
            sorted(
                zip(X_temp.columns, importance),
                key=lambda x: x[1],
                reverse=True
            )
        )

        feature_summary = {
            "n_rows": len(df),
            "n_features": len(df.columns) - 1,
            "target_col": target_c,
            "feature_importance": feature_importance
        }        
        
        # Preprocess
        df_clean = preprocess_dataset(df, target_col=target_c)
        # Note: Preprocessing ensures target is named "Default" in the output/aug code?
        # My preprocessing.py returns X with target_col. 
        # But my augmentation registry functions mostly expect X, y.
        # And they return df with "Default".
        # Let's adjust usage in run_evaluation.
        # In run_evaluation I pass `real_df_processed` (which has target) and `target_col`.
        # Wait, augmentation functions in my `basic.py` etc take (X, y, cat_cols).
        # Preprocessing returns a single DF.
        # Ensure target column name expected by augmentations
        if target_c != "Default":
            df_clean = df_clean.rename(columns={target_c: "Default"})
            target_c = "Default"
        X_clean = df_clean.drop(columns=[target_c])
        y_clean = df_clean[target_c]
        
        # Preprocessing converted everything to numeric (LabelEncoder), so cat_cols list for augs is technically empty or we should track indices.
        # Most of my ported aug functions take `categorical_cols` but some don't use it or use it for specific logic.
        # Since I encoded everything to numeric, I can pass empty list or identify integer columns?
        # Let's pass empty list to treat all as numeric for noise, etc. 
        # (This is a simplification acceptable for the "End-to-end" request context unless specified otherwise).
        
        # Re-verify `run_evaluation` call:
        # `aug_func(X_clean, y_clean, [])`
        
        results = {}
        best_sdqi = -1.0
        best_algo = None
        
        # Parallel Execution
     
            
            # Oh wait, `run_evaluation` signature I wrote above: 
            # `def run_evaluation(algo_name, aug_func, real_df_processed, target_col):`
            # Inside: `synth_df = aug_func(real_df_processed, target_col..., [])` is WRONG if I don't split.
            # I need to fix `run_evaluation` to split X/y.
            
            # Let's rewrite `run_evaluation` correctly inside the file content I am writing now.

        # Correcting logic for the file write:
        
        # Collecting results
        sdqi_results_list = []
        xai_explanations_dict = {}
        
        futures_list = []

        with ThreadPoolExecutor(max_workers=4) as executor:
            for name, func in AUGS.items():
                future = executor.submit(
                    run_evaluation_wrapper, name, func, df_clean, target_c
                )
                futures_list.append((name, future))

            for name, f in futures_list:
                res = f.result()
                if res["success"]:
                    results[name] = res
                    row = res["scores"]
                    sdqi_results_list.append(row)
                    xai_explanations_dict[name] = res["explanation"]

                    if row["sdqi"] > best_sdqi:
                        best_sdqi = row["sdqi"]
                        best_algo = name

        
        # Save SDQI Results CSV
        pd.DataFrame(sdqi_results_list).to_csv("outputs/sdqi_results.csv", index=False)
        
        # Final Report
        final_report = generate_final_report(results, best_algo)
        
        # Add final report to XAI json
        xai_explanations_dict["final_conclusion"] = final_report
        
        # Save XAI JSON
        with open("outputs/xai_explanations.json", "w") as f:
            json.dump(xai_explanations_dict, f, indent=4)
        
        # Construct Final Response
        response_payload = {
            "sdqi_results": sdqi_results_list,
            "best_augmentation": best_algo,
            "xai_explanations": xai_explanations_dict,
            "feature_summary": feature_summary
        }
        
        # Cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        return JSONResponse(content=response_payload)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

def run_evaluation_wrapper(algo_name, aug_func, real_df_full, target_col_name):
    # Prepare X, y
    X = real_df_full.drop(columns=[target_col_name])
    y = real_df_full[target_col_name]
    
    try:
        # Augment
        # Note: ported functions take (X, y, categorical_cols)
        synth_df = aug_func(X, y, [])
        
        # Save output
        synth_df.to_csv(f"outputs/augmented_data/{algo_name}.csv", index=False)
        
        # Evaluate
        # We need to pass synth_df which has "Default" as target presumably (from my porting)
        # And real_df_full. 
        # But valid comparison requires same columns. 
        # real_df_full has original target name. synth_df has "Default".
        # We must align them.
        
        # Align target names
        real_eval = real_df_full.copy()
        real_eval = real_eval.rename(columns={target_col_name: "Default"})
        
        fid = compute_fidelity(real_eval, synth_df)
        util = compute_utility(real_eval, synth_df, "Default")
        priv = compute_privacy(real_eval, synth_df)
        sdqi = compute_sdqi_score(fid, util, priv)
        
        scores = {
            "augmentation_name": algo_name,
            "fidelity": float(fid),
            "utility": float(util),
            "privacy": float(priv),
            "sdqi": float(sdqi)
        }
        
        explanation = generate_explanations(real_eval, synth_df, scores, algo_name, "Default")
        
        return {
            "algorithm": algo_name,
            "scores": scores,
            "explanation": explanation,
            "success": True
        }
    except Exception as e:
        print(f"FAILED {algo_name}: {e}")
        return {"success": False, "error": str(e)}

@app.get("/download/{algo_name}")
async def download_augmented_csv(algo_name: str):
    """
    Returns the augmented CSV file for the given algorithm name.
    """
    file_path = f"outputs/augmented_data/{algo_name}.csv"
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"Augmented data for '{algo_name}' not found. Run evaluation first.")
    return FileResponse(
        path=file_path,
        media_type="text/csv",
        filename=f"{algo_name}_augmented.csv"
    )

# Serve Frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)