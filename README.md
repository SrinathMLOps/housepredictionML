# House Price Prediction - End-to-End ML Project

## Project Overview
Complete end-to-end machine learning project for predicting house prices using regression models. Includes data pipeline, model training with MLflow, FastAPI deployment, Docker containerization, and production deployment options.

## 📊 Dataset Source

This project uses the UK House Price Paid Data from the UK Government:
- **Source**: [UK Government - Price Paid Data Downloads](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads)
- **Dataset**: `pp-2023.csv` (Price Paid Data for 2023)
- **Description**: Contains residential property sales in England and Wales submitted to HM Land Registry for registration
- **License**: Open Government Licence v3.0

## 🎯 What You'll Build

- Data pipeline with cleaning and feature engineering
- Multiple ML models (Linear, Random Forest, XGBoost)
- Experiment tracking with MLflow
- REST API with FastAPI
- Docker containerization
- Drift monitoring
- Production deployment (MLflow or AWS SageMaker)

## 🚀 Quick Start (5 Minutes)

```bash
# 1. Setup environment
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 2. Run pipeline
python src/data_ingest.py
python src/data_cleaning.py
python src/feature_engineering.py
python src/train.py

# 3. Start MLflow UI
mlflow ui
# Open http://localhost:5000

# 4. Start API
uvicorn api.main:app --reload
# Open http://localhost:8000/docs
```

## 📊 Tech Stack Decision: MLflow vs AWS SageMaker

| Factor | MLflow | SageMaker |
|--------|--------|-----------|
| Cost | Free-$50/mo | $100-1000+/mo |
| Setup Time | 5 minutes | 1-2 hours |
| Best For | Development, Small Teams | Enterprise Production |
| Scaling | Manual | Auto-scaling |
| Complexity | Low | High |

**Recommendation: Start with MLflow → Scale to SageMaker when needed**

See `docs/DEPLOYMENT_DECISION_GUIDE.md` for detailed comparison.

## Project Structure
```
HousePricePrediction/
├── data/
│   ├── raw/              # pp-2023.csv goes here
│   └── processed/        # Cleaned data
├── notebooks/
│   └── 01_eda.ipynb     # Exploratory analysis
├── src/
│   ├── data_ingest.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── configs/
│   └── config.yaml
├── reports/
│   ├── eda_report.html
│   └── metrics.json
├── models/
│   └── model.pkl
├── mlruns/              # MLflow tracking
├── docker/
│   └── Dockerfile
├── api/
│   └── main.py          # FastAPI
├── monitoring/
│   └── drift_check.py
└── requirements.txt
```

## 📚 Documentation

- **[Step-by-Step Execution Guide](docs/STEP_BY_STEP_EXECUTION.md)** - Complete walkthrough
- **[MLflow Guide](docs/MLFLOW_GUIDE.md)** - Experiment tracking & deployment
- **[SageMaker Guide](docs/SAGEMAKER_GUIDE.md)** - AWS production deployment
- **[Deployment Decision Guide](docs/DEPLOYMENT_DECISION_GUIDE.md)** - Choose the right platform
- **[Quick Reference](docs/QUICK_REFERENCE.md)** - Commands cheat sheet

## 🏗️ Project Pipeline

```
1. Data Ingestion → 2. Data Cleaning → 3. Feature Engineering
                              ↓
                    4. Model Training (MLflow)
                              ↓
                    5. Model Evaluation
                              ↓
                    6. API Deployment (FastAPI)
                              ↓
                    7. Monitoring (Drift Detection)
                              ↓
        8. Production (MLflow Serving or AWS SageMaker)
```

## 🎓 Learning Path

### Beginner (Week 1-2)
1. Run the complete pipeline locally
2. Understand each step
3. Experiment with different models
4. Compare results in MLflow

### Intermediate (Week 3-4)
1. Deploy API with FastAPI
2. Containerize with Docker
3. Add custom features
4. Tune hyperparameters

### Advanced (Month 2+)
1. Deploy to cloud (AWS/Azure/GCP)
2. Setup CI/CD pipeline
3. Implement A/B testing
4. Add advanced monitoring

## 🔑 Key Features

- **Data Pipeline**: Automated ingestion, cleaning, and feature engineering
- **Multiple Models**: Linear Regression, Random Forest, XGBoost
- **Experiment Tracking**: MLflow for comparing models and parameters
- **Automated EDA**: Comprehensive reports with pandas-profiling
- **REST API**: FastAPI with automatic documentation
- **Containerization**: Docker for easy deployment
- **Monitoring**: Drift detection with Evidently
- **Production Ready**: Deploy to MLflow or AWS SageMaker

## 📈 Expected Results

After running the pipeline, you'll have:
- Cleaned dataset with engineered features
- Trained models with metrics (RMSE, R², MAE)
- Interactive MLflow dashboard
- REST API for predictions
- Drift monitoring reports
- Docker image ready for deployment

## 🛠️ Customization

### Change Model Type
Edit `configs/config.yaml`:
```yaml
model:
  type: "xgboost"  # Options: linear, random_forest, xgboost
```

### Add Features
Edit `src/feature_engineering.py`:
```python
df['price_per_sqft'] = df['price'] / df['sqft']
df['total_rooms'] = df['bedrooms'] + df['bathrooms']
```

### Adjust Hyperparameters
Edit `configs/config.yaml`:
```yaml
model:
  params:
    n_estimators: 200
    max_depth: 8
    learning_rate: 0.05
```

## 🐛 Troubleshooting

See `docs/QUICK_REFERENCE.md` for common issues and solutions.

## 📞 Support

- Check documentation in `docs/` folder
- Review MLflow UI for experiment details
- Verify configuration in `configs/config.yaml`

## 🎯 Next Steps

1. Complete the basic pipeline
2. Experiment with different models
3. Deploy API locally
4. Choose deployment platform (MLflow vs SageMaker)
5. Deploy to production
6. Setup monitoring and alerts
