import pandas as pd
import numpy as np
import os
import io
from fastapi.testclient import TestClient
from backend.main import app

def test_pipeline():
    # 1. Create Dummy CSV
    print("Creating dummy data...")
    df = pd.DataFrame({
        "Feat1": np.random.rand(100),
        "Feat2": np.random.rand(100) * 10,
        "Cat1": np.random.choice(["A", "B", "C"], 100),
        "Default": np.random.choice([0, 1], 100)
    })
    
    csv_file = io.BytesIO()
    df.to_csv(csv_file, index=False)
    csv_file.seek(0)
    
    client = TestClient(app)
    
    # 2. Call API
    print("Sending POST request to /evaluate...")
    response = client.post(
        "/evaluate",
        files={"file": ("dummy.csv", csv_file, "text/csv")}
    )
    
    # 3. Assertions
    print(f"Status Code: {response.status_code}")
    if response.status_code != 200:
        print(response.json())
        exit(1)
        
    data = response.json()
    print("Response JSON keys:", data.keys())
    
    assert "results" in data
    assert "best_algorithm" in data
    assert "explanation" not in data # It's nested in results or top level? Logic in main.py: Top level has recommendation_reason, results has explanation per algo.
    
    results = data["results"]
    print("Algorithms evaluated:", results.keys())
    assert "SMOTE" in results
    assert "RandomOversample" in results
    assert "ADASYN" in results
    assert "GaussianNoise" in results
    
    # Check SDQI csv
    assert os.path.exists("sdqi_results.csv")
    print("sdqi_results.csv created successfully.")
    
    print("Test Passed!")

if __name__ == "__main__":
    test_pipeline()
