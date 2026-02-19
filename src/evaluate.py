import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import json
import os
import yaml

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def evaluate_model():
    config = load_config()
    
    print("Loading model and data...")
    model = joblib.load('models/model.pkl')
    df = pd.read_csv('data/processed/features.csv')
    
    target_col = config['features']['target']
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Predictions
    y_pred = model.predict(X)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    mape = np.mean(np.abs((y - y_pred) / y)) * 100
    
    metrics = {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "mape": float(mape)
    }
    
    # Save metrics
    os.makedirs('reports', exist_ok=True)
    with open('reports/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"\n{'='*50}")
    print("Model Evaluation Metrics")
    print(f"{'='*50}")
    print(f"RMSE:  {rmse:.2f}")
    print(f"MAE:   {mae:.2f}")
    print(f"R²:    {r2:.4f}")
    print(f"MAPE:  {mape:.2f}%")
    print(f"{'='*50}")
    
    # Visualization
    plt.figure(figsize=(12, 5))
    
    # Actual vs Predicted
    plt.subplot(1, 2, 1)
    plt.scatter(y, y_pred, alpha=0.5)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Actual vs Predicted')
    
    # Residuals
    plt.subplot(1, 2, 2)
    residuals = y - y_pred
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--', lw=2)
    plt.xlabel('Predicted Price')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    
    plt.tight_layout()
    plt.savefig('reports/evaluation_plots.png', dpi=300, bbox_inches='tight')
    print("\nPlots saved to: reports/evaluation_plots.png")
    
    return metrics

if __name__ == "__main__":
    metrics = evaluate_model()
