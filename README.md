# SDQI Data Augmentation Evaluation System

## How to Run in VS Code

### 1. Prerequisites
- Python 3.8 or higher installed.
- VS Code installed with the "Python" extension.

### 2. Setup Environment

1.  **Open the Folder**: Open this folder (`Main_xag1_basil`) in VS Code.
2.  **Open Terminal**: Press `` Ctrl + ` `` (backtick) to open the integrated terminal.

### 3. Install Dependencies
Run the following command to install the required libraries:

```bash
pip install -r requirements.txt
```

*(Note: It is recommended to use a virtual environment. You can create one with `python -m venv venv` and activate it using `venv\Scripts\activate` on Windows, then install requirements.)*

### 4. Run the Backend Server
Start the FastAPI server using `uvicorn`. This command runs the `app` instance defined in `backend/main.py`.

```bash
uvicorn backend.main:app --reload
```
- The `--reload` flag enables auto-reload on code changes.
- The server will start at `http://127.0.0.1:8000`.

### 5. Use the System

#### Option A: Swagger UI (Browser)
1.  Open your browser and go to: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
2.  Click on the `POST /evaluate` endpoint.
3.  Click **Try it out**.
4.  Upload a CSV file (e.g., `dummy_data.csv` if you generated one).
5.  Click **Execute**.
6.  Scroll down to see the JSON response with SDQI scores and the recommended algorithm.

#### Option B: Automated Test Script
Run the included test script to verify everything works fully automated:

```bash
python test_system.py
```
This script generates a dummy dataset, sends it to the API, and checks the results.

#### Option C: Curl Command
```bash
curl -X POST "http://localhost:8000/evaluate" -F "file=@path_to_your_file.csv"
```

### 6. Output Files
- **SDQI Results**: A file `sdqi_results.csv` will be generated in the root folder containing the scores for each algorithm.

### Troubleshooting
- **Module Not Found**: Ensure you are running commands from the root directory (`Main_xag1_basil`) and the virtual environment is active.
- **Port In Use**: If port 8000 is busy, try `uvicorn backend.main:app --reload --port 8001`.
