import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import mlflow
import mlflow.sklearn
import yaml
import joblib
import os

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def train_model():
    config = load_config()
    
    # Setup MLflow
    mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
    mlflow.set_experiment(config['mlflow']['experiment_name'])
    
    print("Loading feature data...")
    df = pd.read_csv('data/processed/features.csv')
    
    # Prepare features and target
    target_col = config['features']['target']
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=config['data']['test_size'],
        random_state=config['data']['random_state']
    )
    
    # Save reference data for drift monitoring
    reference_df = X_train.copy()
    reference_df[target_col] = y_train
    reference_df.to_csv(config['monitoring']['reference_data_path'], index=False)
    
    # Start MLflow run
    with mlflow.start_run():
        # Select model
        model_type = config['model']['type']
        params = config['model']['params']
        
        if model_type == 'linear':
            model = LinearRegression()
        elif model_type == 'random_forest':
            model = RandomForestRegressor(**params)
        elif model_type == 'xgboost':
            model = XGBRegressor(**params)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        print(f"Training {model_type} model...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        train_mae = mean_absolute_error(y_train, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        
        # Log to MLflow
        mlflow.log_params(params)
        mlflow.log_param("model_type", model_type)
        mlflow.log_metric("train_rmse", train_rmse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("train_mae", train_mae)
        mlflow.log_metric("test_mae", test_mae)
        mlflow.log_metric("train_r2", train_r2)
        mlflow.log_metric("test_r2", test_r2)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        # Save model locally
        os.makedirs('models', exist_ok=True)
        joblib.dump(model, 'models/model.pkl')
        
        print(f"\n{'='*50}")
        print(f"Model: {model_type}")
        print(f"{'='*50}")
        print(f"Train RMSE: {train_rmse:.2f}")
        print(f"Test RMSE:  {test_rmse:.2f}")
        print(f"Train MAE:  {train_mae:.2f}")
        print(f"Test MAE:   {test_mae:.2f}")
        print(f"Train R²:   {train_r2:.4f}")
        print(f"Test R²:    {test_r2:.4f}")
        print(f"{'='*50}")
        
        return model, test_rmse, test_r2

if __name__ == "__main__":
    model, rmse, r2 = train_model()
