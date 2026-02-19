import pandas as pd
import numpy as np
import joblib
import yaml

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def predict(input_data):
    """
    Make predictions on new data
    
    Args:
        input_data: dict or DataFrame with feature values
    
    Returns:
        predictions: array of predicted prices
    """
    # Load model and preprocessors
    model = joblib.load('models/model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    label_encoders = joblib.load('models/label_encoders.pkl')
    
    # Convert to DataFrame if dict
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    else:
        df = input_data.copy()
    
    # Apply label encoding
    for col, le in label_encoders.items():
        if col in df.columns:
            df[col] = le.transform(df[col].astype(str))
    
    # Apply scaling
    df_scaled = scaler.transform(df)
    
    # Predict
    predictions = model.predict(df_scaled)
    
    return predictions

if __name__ == "__main__":
    # Example prediction
    sample_input = {
        'sqft': 2000,
        'bedrooms': 3,
        'bathrooms': 2,
        'age': 10,
        'lot_size': 5000,
        'neighborhood': 'Downtown',
        'style': 'Modern',
        'location': 'Urban',
        'condition': 'Good'
    }
    
    prediction = predict(sample_input)
    print(f"Predicted Price: ${prediction[0]:,.2f}")
