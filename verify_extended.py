import pandas as pd
import numpy as np
import os
import io
import time
from fastapi.testclient import TestClient
from backend.main import app

def test_extended_pipeline():
    # 1. Create Dummy CSV
    print("Creating dummy data...")
    df = pd.DataFrame({
        "Feat1": np.random.rand(50), # Smaller for speed
        "Feat2": np.random.rand(50) * 10,
        "Cat1": np.random.choice(["A", "B", "C"], 50),
        "Default": np.random.choice([0, 1], 50)
    })
    
    csv_file = io.BytesIO()
    df.to_csv(csv_file, index=False)
    csv_file.seek(0)
    
    client = TestClient(app)
    
    # 2. Call API
    print("Sending POST request to /evaluate...")
    start_time = time.time()
    response = client.post(
        "/evaluate",
        files={"file": ("dummy.csv", csv_file, "text/csv")}
    )
    print(f"Time taken: {time.time() - start_time:.2f}s")
    
    # 3. Assertions
    print(f"Status Code: {response.status_code}")
    if response.status_code != 200:
        print(response.json())
        exit(1)
        
    data = response.json()
    
    # Check JSON Structure
    assert "sdqi_results" in data
    assert "best_augmentation" in data
    assert "xai_explanations" in data
    assert "feature_summary" in data
    
    # Check Results Count (Should be 13 from registry)
    # Some might fail if dummy data is too small for kNN etc (e.g. SMOTE), but "success" flag handles it.
    # The API filters out failed ones from 'results' dict but returns success=False?
    # In my updated main.py, I return `sdqi_results_list` containing only successes.
    # Let's see how many succeeded.
    
    results = data["sdqi_results"]
    print(f"Successful evaluations: {len(results)}")
    if len(results) == 0:
        print("All evaluations failed!")
        exit(1)
        
    # Check Files
    print("Checking output files...")
    assert os.path.exists("outputs/sdqi_results.csv")
    assert os.path.exists("outputs/xai_explanations.json")
    
    # Check Augmented Data Files
    aug_files = os.listdir("outputs/augmented_data")
    print(f"Generated {len(aug_files)} augmented datasets.")
    assert len(aug_files) > 0
    
    print("Test Passed!")

if __name__ == "__main__":
    test_extended_pipeline()
