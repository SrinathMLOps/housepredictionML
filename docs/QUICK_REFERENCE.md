# Quick Reference Guide

## One-Command Pipeline

```bash
# Run entire pipeline
python src/data_ingest.py && python src/data_cleaning.py && python src/feature_engineering.py && python src/train.py && python src/evaluate.py
```

## Essential Commands

### Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Data Pipeline
```bash
python src/data_ingest.py       # Load raw data
python src/data_cleaning.py     # Clean data
python src/feature_engineering.py  # Engineer features
```

### Training
```bash
python src/train.py             # Train model
mlflow ui                       # View experiments
```

### Evaluation
```bash
python src/evaluate.py          # Evaluate model
```

### Deployment
```bash
uvicorn api.main:app --reload   # Start API
python monitoring/drift_check.py  # Check drift
```

### Docker
```bash
docker build -t house-price-api .
docker run -p 8000:8000 house-price-api
```

## File Structure Quick Reference

```
├── data/
│   ├── raw/              # Original data
│   └── processed/        # Cleaned & engineered data
├── src/
│   ├── data_ingest.py    # Step 1: Load data
│   ├── data_cleaning.py  # Step 2: Clean data
│   ├── feature_engineering.py  # Step 3: Create features
│   ├── train.py          # Step 4: Train model
│   ├── evaluate.py       # Step 5: Evaluate model
│   └── predict.py        # Step 6: Make predictions
├── models/               # Saved models
├── reports/              # Metrics & plots
├── api/main.py          # FastAPI endpoint
└── configs/config.yaml  # Configuration
```

## Configuration Quick Edit

Edit `configs/config.yaml`:

```yaml
# Change model type
model:
  type: "xgboost"  # Options: linear, random_forest, xgboost

# Adjust hyperparameters
model:
  params:
    n_estimators: 100
    max_depth: 6
    learning_rate: 0.1
```

## API Endpoints

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sqft":2000,"bedrooms":3,"bathrooms":2,"age":10,"lot_size":5000,"neighborhood":"Downtown","style":"Modern","location":"Urban","condition":"Good"}'

# API docs
http://localhost:8000/docs
```

## MLflow Commands

```bash
mlflow ui                        # Start UI
mlflow ui --port 5001           # Custom port
mlflow models serve -m models:/house_price_model/Production -p 5001  # Serve model
```

## Common Workflows

### Experiment with New Model

1. Edit `configs/config.yaml`
2. Run `python src/train.py`
3. Check MLflow UI
4. Compare with previous runs

### Deploy New Version

1. Train better model
2. Register in MLflow
3. Update API to load new model
4. Restart API

### Monitor Production

1. Collect new data
2. Run `python monitoring/drift_check.py`
3. Check drift report
4. Retrain if needed

## Troubleshooting Quick Fixes

### Model not found
```bash
python src/train.py  # Retrain
```

### API won't start
```bash
# Check if model exists
dir models
# Check if port is free
netstat -ano | findstr :8000
```

### MLflow UI issues
```bash
mlflow ui --port 5001  # Try different port
```

### Large file issues
```python
# In data_ingest.py, add sampling
df = df.sample(n=100000, random_state=42)
```

## Performance Tips

1. Use XGBoost for best accuracy
2. Tune hyperparameters in config.yaml
3. Add more features in feature_engineering.py
4. Use cross-validation for robust evaluation
5. Monitor drift regularly

## Deployment Decision Tree

```
Need production deployment?
├─ No → Use MLflow local serving
└─ Yes
   ├─ Small scale (<1000 req/day) → FastAPI + Docker
   ├─ Medium scale → MLflow + Cloud VM
   └─ Large scale → AWS SageMaker
```

## Cost Estimates

### Local (MLflow)
- Cost: $0
- Setup: 5 minutes
- Best for: Development

### Cloud VM (FastAPI + Docker)
- Cost: $10-50/month
- Setup: 30 minutes
- Best for: Small production

### AWS SageMaker
- Cost: $50-500+/month
- Setup: 1-2 hours
- Best for: Enterprise production

## Key Metrics to Track

- RMSE: Lower is better (prediction error)
- R²: Higher is better (0-1, model fit)
- MAE: Lower is better (average error)
- MAPE: Lower is better (percentage error)

## Model Selection Guide

| Model | Pros | Cons | When to Use |
|-------|------|------|-------------|
| Linear | Fast, interpretable | Low accuracy | Baseline |
| Random Forest | Good accuracy, robust | Slower | Medium datasets |
| XGBoost | Best accuracy | Needs tuning | Production |

## Feature Engineering Ideas

```python
# Add to feature_engineering.py
df['price_per_sqft'] = df['price'] / df['sqft']
df['total_rooms'] = df['bedrooms'] + df['bathrooms']
df['age_category'] = pd.cut(df['age'], bins=[0, 5, 10, 20, 100])
df['is_luxury'] = (df['price'] > df['price'].quantile(0.9)).astype(int)
```

## Useful Python Snippets

### Load and predict
```python
import joblib
model = joblib.load('models/model.pkl')
prediction = model.predict(X_new)
```

### Check model performance
```python
import json
with open('reports/metrics.json') as f:
    metrics = json.load(f)
print(f"R²: {metrics['r2']:.4f}")
```

### Load MLflow model
```python
import mlflow
model = mlflow.pyfunc.load_model("models:/house_price_model/Production")
```

## Documentation Links

- Full Guide: `docs/STEP_BY_STEP_EXECUTION.md`
- MLflow: `docs/MLFLOW_GUIDE.md`
- SageMaker: `docs/SAGEMAKER_GUIDE.md`
- Main README: `README.md`
