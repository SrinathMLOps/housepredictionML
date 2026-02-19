# 🚀 Get Started in 3 Steps

## Your pp-2023.csv is ready! Let's build an end-to-end ML project.

### Step 1: Setup (5 minutes)

```bash
# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Understand Your Data (5 minutes)

```bash
# Quick data inspection
python -c "import pandas as pd; df = pd.read_csv('pp-2023.csv', nrows=5); print('Columns:', df.columns.tolist()); print(df.head())"
```

**Important:** Based on the columns you see, update `configs/config.yaml` to match your data.

See `docs/DATA_PREPARATION.md` for detailed guidance.

### Step 3: Run the Pipeline (10 minutes)

```bash
# Run all steps
python src/data_ingest.py
python src/data_cleaning.py
python src/feature_engineering.py
python src/train.py
python src/evaluate.py
```

## 🎉 You're Done!

Now you have:
- ✅ Cleaned and processed data
- ✅ Trained ML model
- ✅ Evaluation metrics
- ✅ Model saved and ready to deploy

## 🔍 View Results

### Option 1: MLflow UI
```bash
mlflow ui
# Open http://localhost:5000
```

### Option 2: Check Metrics
```bash
type reports\metrics.json
```

### Option 3: View Plots
```bash
start reports\evaluation_plots.png
```

## 🌐 Deploy API (5 minutes)

```bash
uvicorn api.main:app --reload
# Open http://localhost:8000/docs
```

Test with sample data in the interactive docs!

## 📚 What's Next?

### Beginner Path
1. ✅ Complete basic pipeline (you just did this!)
2. 📖 Read `docs/STEP_BY_STEP_EXECUTION.md`
3. 🧪 Experiment with different models
4. 📊 Compare results in MLflow

### Intermediate Path
1. 🔧 Customize features in `src/feature_engineering.py`
2. ⚙️ Tune hyperparameters in `configs/config.yaml`
3. 🐳 Build Docker image: `docker build -t house-price-api .`
4. 📈 Setup monitoring: `python monitoring/drift_check.py`

### Advanced Path
1. ☁️ Deploy to cloud (see `docs/MLFLOW_GUIDE.md`)
2. 🚀 Scale to AWS SageMaker (see `docs/SAGEMAKER_GUIDE.md`)
3. 🔄 Setup CI/CD pipeline
4. 📊 Implement A/B testing

## 📖 Documentation Quick Links

| Document | Purpose | Time |
|----------|---------|------|
| [Step-by-Step Guide](docs/STEP_BY_STEP_EXECUTION.md) | Complete walkthrough | 60 min |
| [Quick Reference](docs/QUICK_REFERENCE.md) | Command cheat sheet | 5 min |
| [Data Preparation](docs/DATA_PREPARATION.md) | Configure for your data | 10 min |
| [MLflow Guide](docs/MLFLOW_GUIDE.md) | Experiment tracking | 20 min |
| [SageMaker Guide](docs/SAGEMAKER_GUIDE.md) | AWS deployment | 60 min |
| [Deployment Decision](docs/DEPLOYMENT_DECISION_GUIDE.md) | Choose platform | 10 min |

## 🆘 Troubleshooting

### Issue: Large file error
```bash
# Sample your data first
python -c "import pandas as pd; df = pd.read_csv('pp-2023.csv', nrows=50000); df.to_csv('pp-2023-sample.csv', index=False)"
# Then update config.yaml to use pp-2023-sample.csv
```

### Issue: Column not found
```bash
# Check your columns
python -c "import pandas as pd; print(pd.read_csv('pp-2023.csv', nrows=1).columns.tolist())"
# Update configs/config.yaml with correct column names
```

### Issue: Model not training
```bash
# Check if data exists
dir data\processed
# Re-run pipeline if needed
python src/data_ingest.py
python src/data_cleaning.py
python src/feature_engineering.py
```

## 💡 Pro Tips

1. **Start Small**: Use a sample of your data first (50k rows)
2. **Check Often**: Run `mlflow ui` to track experiments
3. **Iterate Fast**: Try different models quickly
4. **Document**: Keep notes on what works
5. **Deploy Early**: Get API running to test end-to-end

## 🎯 Success Metrics

After completing this project, you'll have:
- ✅ Working ML pipeline
- ✅ Trained model with metrics (RMSE, R², MAE)
- ✅ REST API for predictions
- ✅ Docker container
- ✅ Monitoring setup
- ✅ Production deployment knowledge

## 🤝 Need Help?

1. Check `docs/QUICK_REFERENCE.md` for common commands
2. Review `docs/DATA_PREPARATION.md` for data issues
3. Read error messages carefully
4. Check MLflow UI for experiment details

## 🎓 Learning Resources

- **MLflow**: https://mlflow.org/docs/latest/tutorials-and-examples/tutorial.html
- **FastAPI**: https://fastapi.tiangolo.com/tutorial/
- **Scikit-learn**: https://scikit-learn.org/stable/tutorial/index.html
- **XGBoost**: https://xgboost.readthedocs.io/en/stable/tutorials/model.html

## 🚀 Ready to Start?

```bash
# Let's go!
python src/data_ingest.py
```

Good luck! 🎉
