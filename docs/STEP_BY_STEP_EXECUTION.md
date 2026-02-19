# Step-by-Step Execution Guide

## Complete End-to-End Pipeline

Follow these steps in order to complete the house price prediction project.

## Phase 1: Environment Setup (5 minutes)

### Step 1: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
python -c "import pandas, sklearn, xgboost, mlflow; print('All packages installed!')"
```

## Phase 2: Data Pipeline (15 minutes)

### Step 4: Move Data File

```bash
# Your pp-2023.csv is in root, keep it there for now
# The script will handle it
```

### Step 5: Data Ingestion

```bash
python src/data_ingest.py
```

Expected output:
```
Loading raw data...
Loaded 100000 rows...
Loaded 200000 rows...
Data ingested: (XXXXX, XX)
Columns: [...]
Saved to: data/raw/pp-2023.csv
```

### Step 6: Data Cleaning

```bash
python src/data_cleaning.py
```

Expected output:
```
Loading raw data...
Initial shape: (XXXXX, XX)
Missing values: ...
After removing duplicates: (XXXXX, XX)
After cleaning: (XXXXX, XX)
Cleaned data saved to: data/processed/cleaned_data.csv
```

### Step 7: Feature Engineering

```bash
python src/feature_engineering.py
```

Expected output:
```
Loading cleaned data...
Feature engineering complete: (XXXXX, XX)
Features: [...]
```

## Phase 3: Exploratory Data Analysis (20 minutes)

### Step 8: Run Jupyter Notebook

```bash
jupyter notebook notebooks/01_eda.ipynb
```

In the notebook:
1. Run all cells sequentially
2. Review distributions
3. Check correlations
4. Generate automated EDA report
5. Document key insights

The automated report will be saved to `reports/eda_report.html`

### Step 9: Review EDA Report

```bash
# Open in browser
start reports/eda_report.html  # Windows
open reports/eda_report.html   # Mac
xdg-open reports/eda_report.html  # Linux
```

## Phase 4: Model Training (10 minutes)

### Step 10: Start MLflow UI

Open a new terminal:

```bash
# Activate environment
venv\Scripts\activate

# Start MLflow
mlflow ui
```

Keep this running. Access at http://localhost:5000

### Step 11: Train Baseline Model (Linear Regression)

Edit `configs/config.yaml`:
```yaml
model:
  type: "linear"
```

```bash
python src/train.py
```

### Step 12: Train Random Forest

Edit `configs/config.yaml`:
```yaml
model:
  type: "random_forest"
  params:
    n_estimators: 100
    max_depth: 10
    random_state: 42
```

```bash
python src/train.py
```

### Step 13: Train XGBoost (Best Model)

Edit `configs/config.yaml`:
```yaml
model:
  type: "xgboost"
  params:
    n_estimators: 100
    max_depth: 6
    learning_rate: 0.1
    random_state: 42
```

```bash
python src/train.py
```

### Step 14: Compare Models in MLflow

1. Go to http://localhost:5000
2. Click on "house_price_prediction" experiment
3. Select all 3 runs
4. Click "Compare"
5. Review metrics (RMSE, R², MAE)
6. Identify best model

## Phase 5: Model Evaluation (5 minutes)

### Step 15: Evaluate Best Model

```bash
python src/evaluate.py
```

Expected output:
```
==================================================
Model Evaluation Metrics
==================================================
RMSE:  XXXXX.XX
MAE:   XXXXX.XX
R²:    0.XXXX
MAPE:  XX.XX%
==================================================

Plots saved to: reports/evaluation_plots.png
```

### Step 16: Review Evaluation

```bash
# View metrics
type reports\metrics.json  # Windows
cat reports/metrics.json   # Mac/Linux

# View plots
start reports\evaluation_plots.png  # Windows
```

## Phase 6: API Deployment (10 minutes)

### Step 17: Test Prediction Script

```bash
python src/predict.py
```

Expected output:
```
Predicted Price: $XXX,XXX.XX
```

### Step 18: Start FastAPI Server

```bash
uvicorn api.main:app --reload
```

Expected output:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
```

### Step 19: Test API

Open browser: http://localhost:8000/docs

Try the `/predict` endpoint with sample data:
```json
{
  "sqft": 2000,
  "bedrooms": 3,
  "bathrooms": 2,
  "age": 10,
  "lot_size": 5000,
  "neighborhood": "Downtown",
  "style": "Modern",
  "location": "Urban",
  "condition": "Good"
}
```

Or use curl:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"sqft\":2000,\"bedrooms\":3,\"bathrooms\":2,\"age\":10,\"lot_size\":5000,\"neighborhood\":\"Downtown\",\"style\":\"Modern\",\"location\":\"Urban\",\"condition\":\"Good\"}"
```

## Phase 7: Monitoring (5 minutes)

### Step 20: Check for Data Drift

```bash
python monitoring/drift_check.py
```

Expected output:
```
==================================================
Drift Detection Results
==================================================
Drift Detected: False/True
Drifted Features: X
Features: [...]
Drift Percentage: XX.XX%
==================================================

Detailed report saved to: reports/drift_report.html
```

### Step 21: Review Drift Report

```bash
start reports\drift_report.html  # Windows
```

## Phase 8: Docker Deployment (10 minutes)

### Step 22: Build Docker Image

```bash
cd docker
docker build -t house-price-api ..
```

### Step 23: Run Docker Container

```bash
docker run -p 8000:8000 house-price-api
```

### Step 24: Test Dockerized API

```bash
curl http://localhost:8000/health
```

## Phase 9: Production Deployment (Optional)

### Option A: MLflow Serving (Simple)

```bash
mlflow models serve -m models:/house_price_model/Production -p 5001
```

### Option B: AWS SageMaker (Production)

Follow `docs/SAGEMAKER_GUIDE.md` for detailed steps:

1. Setup AWS credentials
2. Create S3 bucket
3. Package model
4. Deploy to SageMaker
5. Setup auto-scaling
6. Monitor with CloudWatch

## Verification Checklist

- [ ] Environment setup complete
- [ ] Data ingested and cleaned
- [ ] Features engineered
- [ ] EDA report generated
- [ ] Multiple models trained
- [ ] Best model selected in MLflow
- [ ] Model evaluated (RMSE, R², MAE)
- [ ] API running and tested
- [ ] Drift monitoring configured
- [ ] Docker image built
- [ ] (Optional) Deployed to production

## Common Issues & Solutions

### Issue 1: Large CSV File

If `pp-2023.csv` is too large:

```python
# Modify src/data_ingest.py to sample
df = df.sample(n=100000, random_state=42)
```

### Issue 2: Missing Columns

If your CSV has different columns, update `configs/config.yaml`:

```yaml
features:
  numerical:
    - [your_numerical_columns]
  categorical:
    - [your_categorical_columns]
  target: "[your_target_column]"
```

### Issue 3: MLflow UI Not Starting

```bash
# Use different port
mlflow ui --port 5001
```

### Issue 4: API Not Loading Model

```bash
# Check if model exists
dir models  # Windows
ls models   # Mac/Linux

# Retrain if missing
python src/train.py
```

## Performance Benchmarks

Expected execution times:
- Data ingestion: 2-5 minutes (depends on file size)
- Data cleaning: 1-2 minutes
- Feature engineering: 1-2 minutes
- Model training: 2-5 minutes per model
- Evaluation: 30 seconds
- API startup: 5 seconds

## Next Steps

1. Experiment with hyperparameter tuning
2. Add more features
3. Try ensemble methods
4. Setup CI/CD pipeline
5. Deploy to cloud (AWS/Azure/GCP)
6. Implement A/B testing
7. Add model monitoring
8. Setup alerting for drift

## Resources

- MLflow Guide: `docs/MLFLOW_GUIDE.md`
- SageMaker Guide: `docs/SAGEMAKER_GUIDE.md`
- Main README: `README.md`

## Support

If you encounter issues:
1. Check error messages carefully
2. Review logs in terminal
3. Check MLflow UI for experiment details
4. Verify file paths in config.yaml
5. Ensure all dependencies are installed
