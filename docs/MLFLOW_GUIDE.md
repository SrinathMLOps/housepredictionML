# MLflow Complete Guide

## What is MLflow?

MLflow is an open-source platform for managing the ML lifecycle, including experimentation, reproducibility, and deployment.

## Why MLflow for This Project?

- Free and open-source
- Easy local setup (5 minutes)
- Perfect for development and small teams
- Experiment tracking built-in
- Model registry for versioning
- Can scale to production later

## Setup & Installation

### 1. Install MLflow

```bash
pip install mlflow
```

### 2. Start MLflow UI

```bash
# From project root
mlflow ui

# Access at http://localhost:5000
```

## Core Features

### 1. Experiment Tracking

MLflow automatically logs:
- Parameters (model hyperparameters)
- Metrics (RMSE, R², MAE)
- Artifacts (model files, plots)
- Code version
- Start/end time

Example from `src/train.py`:

```python
import mlflow

mlflow.set_experiment("house_price_prediction")

with mlflow.start_run():
    # Log parameters
    mlflow.log_param("model_type", "xgboost")
    mlflow.log_param("n_estimators", 100)
    
    # Train model
    model.fit(X_train, y_train)
    
    # Log metrics
    mlflow.log_metric("test_rmse", rmse)
    mlflow.log_metric("test_r2", r2)
    
    # Log model
    mlflow.sklearn.log_model(model, "model")
```

### 2. Compare Experiments

In MLflow UI:
1. Go to http://localhost:5000
2. Select multiple runs
3. Click "Compare"
4. View side-by-side metrics and parameters

### 3. Model Registry

```python
# Register best model
mlflow.register_model(
    model_uri="runs:/RUN_ID/model",
    name="house_price_model"
)

# Transition to production
client = mlflow.tracking.MlflowClient()
client.transition_model_version_stage(
    name="house_price_model",
    version=1,
    stage="Production"
)
```

### 4. Load Model for Inference

```python
import mlflow

# Load latest production model
model = mlflow.pyfunc.load_model(
    model_uri="models:/house_price_model/Production"
)

# Predict
predictions = model.predict(X_new)
```

## Workflow

### Step 1: Run Experiments

```bash
# Try different models
python src/train.py  # XGBoost (default)

# Edit config.yaml to try others
# model.type: "random_forest"
python src/train.py

# model.type: "linear"
python src/train.py
```

### Step 2: View Results

```bash
mlflow ui
```

Navigate to:
- Experiments → house_price_prediction
- Compare runs
- Select best model

### Step 3: Register Best Model

```python
# In Python or notebook
import mlflow

# Find best run ID from UI
best_run_id = "abc123..."

# Register model
mlflow.register_model(
    f"runs:/{best_run_id}/model",
    "house_price_model"
)
```

### Step 4: Deploy

```python
# Load and serve
import mlflow

model = mlflow.pyfunc.load_model("models:/house_price_model/Production")

# Use in API (already implemented in api/main.py)
```

## Advanced Features

### 1. Hyperparameter Tuning with MLflow

```python
import mlflow
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 6, 9],
    'learning_rate': [0.01, 0.1, 0.3]
}

with mlflow.start_run():
    grid_search = GridSearchCV(XGBRegressor(), param_grid, cv=5)
    grid_search.fit(X_train, y_train)
    
    # Log all trials
    for i, params in enumerate(grid_search.cv_results_['params']):
        with mlflow.start_run(nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("cv_score", grid_search.cv_results_['mean_test_score'][i])
```

### 2. Log Plots and Artifacts

```python
import matplotlib.pyplot as plt
import mlflow

with mlflow.start_run():
    # Create plot
    plt.scatter(y_test, y_pred)
    plt.savefig("predictions.png")
    
    # Log plot
    mlflow.log_artifact("predictions.png")
    
    # Log any file
    mlflow.log_artifact("reports/metrics.json")
```

### 3. Custom Metrics

```python
import mlflow

# Log custom metrics
mlflow.log_metric("mape", mape)
mlflow.log_metric("prediction_time_ms", pred_time)
mlflow.log_metric("model_size_mb", model_size)
```

### 4. Tags for Organization

```python
with mlflow.start_run():
    mlflow.set_tag("team", "data-science")
    mlflow.set_tag("project", "house-price")
    mlflow.set_tag("environment", "production")
```

## MLflow Serving

### Option 1: Local Serving

```bash
# Serve model as REST API
mlflow models serve -m models:/house_price_model/Production -p 5001

# Test
curl -X POST http://localhost:5001/invocations \
  -H 'Content-Type: application/json' \
  -d '{"columns": ["sqft", "bedrooms", ...], "data": [[2000, 3, ...]]}'
```

### Option 2: Docker Deployment

```bash
# Build Docker image with MLflow
mlflow models build-docker -m models:/house_price_model/Production -n house-price-model

# Run container
docker run -p 5001:8080 house-price-model
```

## Best Practices

### 1. Experiment Naming

```python
# Use descriptive names
mlflow.set_experiment("house_price_v2_feature_engineering")
mlflow.set_experiment("house_price_xgboost_tuning")
```

### 2. Run Naming

```python
with mlflow.start_run(run_name="xgboost_100_trees"):
    # training code
```

### 3. Log Everything

```python
with mlflow.start_run():
    # Parameters
    mlflow.log_params(config['model']['params'])
    
    # Metrics
    mlflow.log_metrics({
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
        "train_r2": train_r2,
        "test_r2": test_r2
    })
    
    # Artifacts
    mlflow.log_artifact("configs/config.yaml")
    mlflow.log_artifact("reports/evaluation_plots.png")
```

### 4. Model Versioning

```python
# Always version models
mlflow.register_model(
    model_uri=f"runs:/{run_id}/model",
    name="house_price_model",
    tags={"version": "v1.2.0", "date": "2024-01-15"}
)
```

## Troubleshooting

### Issue: MLflow UI not starting

```bash
# Check if port 5000 is in use
netstat -ano | findstr :5000

# Use different port
mlflow ui --port 5001
```

### Issue: Can't find experiments

```bash
# Check tracking URI
echo $MLFLOW_TRACKING_URI

# Set explicitly
export MLFLOW_TRACKING_URI=file:///path/to/mlruns
```

### Issue: Model not loading

```python
# Check model registry
from mlflow.tracking import MlflowClient
client = MlflowClient()
models = client.search_registered_models()
print(models)
```

## MLflow vs Alternatives

| Feature | MLflow | Weights & Biases | Neptune.ai |
|---------|--------|------------------|------------|
| Cost | Free | Free tier limited | Free tier limited |
| Setup | 5 min | 10 min | 10 min |
| UI | Good | Excellent | Excellent |
| Collaboration | Basic | Advanced | Advanced |
| Best For | Solo/small teams | Teams | Enterprise |

## Integration with FastAPI

Already implemented in `api/main.py`:

```python
# Load MLflow model
model_uri = "models:/house_price_model/Production"
model = mlflow.pyfunc.load_model(model_uri)

@app.post("/predict")
def predict(features: HouseFeatures):
    prediction = model.predict(features)
    return {"price": prediction}
```

## Scaling MLflow

### Remote Tracking Server

```bash
# Start server
mlflow server \
  --backend-store-uri postgresql://user:pass@localhost/mlflow \
  --default-artifact-root s3://my-bucket/mlflow \
  --host 0.0.0.0

# Connect from code
mlflow.set_tracking_uri("http://mlflow-server:5000")
```

### Database Backend

```python
# Use PostgreSQL instead of file system
mlflow.set_tracking_uri("postgresql://user:pass@localhost/mlflow")
```

## Next Steps

1. Run experiments with different models
2. Compare results in MLflow UI
3. Register best model
4. Deploy with FastAPI
5. Monitor predictions
6. Retrain and version models

## Resources

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [MLflow Examples](https://github.com/mlflow/mlflow/tree/master/examples)
- [MLflow Tutorials](https://mlflow.org/docs/latest/tutorials-and-examples/index.html)
