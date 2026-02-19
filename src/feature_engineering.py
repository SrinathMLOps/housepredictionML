import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import yaml
import joblib
import os

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def engineer_features():
    config = load_config()
    
    print("Loading cleaned data...")
    df = pd.read_csv(config['data']['processed_path'])
    
    # Create age feature if year_built exists
    if 'year_built' in df.columns:
        df['age'] = 2023 - df['year_built']
    
    # Create price per sqft if both exist
    if 'price' in df.columns and 'sqft' in df.columns:
        df['price_per_sqft'] = df['price'] / df['sqft']
    
    # Create total rooms
    if 'bedrooms' in df.columns and 'bathrooms' in df.columns:
        df['total_rooms'] = df['bedrooms'] + df['bathrooms']
    
    # Encode categorical variables
    categorical_cols = df.select_dtypes(include=['object']).columns
    label_encoders = {}
    
    for col in categorical_cols:
        if col != config['features']['target']:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
    
    # Scale numerical features
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    numerical_cols = [col for col in numerical_cols if col != config['features']['target']]
    
    scaler = StandardScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    # Save preprocessors
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(label_encoders, 'models/label_encoders.pkl')
    
    # Save feature engineered data
    df.to_csv('data/processed/features.csv', index=False)
    
    print(f"Feature engineering complete: {df.shape}")
    print(f"Features: {df.columns.tolist()}")
    
    return df

if __name__ == "__main__":
    df = engineer_features()
