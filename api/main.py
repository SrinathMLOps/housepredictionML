from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict

app = FastAPI(
    title="House Price Prediction API",
    description="Predict house prices using ML model",
    version="1.0.0"
)

# Load model and preprocessors at startup
try:
    model = joblib.load('models/model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    label_encoders = joblib.load('models/label_encoders.pkl')
except Exception as e:
    print(f"Error loading models: {e}")
    model = None

class HouseFeatures(BaseModel):
    sqft: float
    bedrooms: int
    bathrooms: int
    age: int
    lot_size: float
    neighborhood: str
    style: str
    location: str
    condition: str

class PredictionResponse(BaseModel):
    predicted_price: float
    confidence_interval: Dict[str, float]

@app.get("/")
def root():
    return {
        "message": "House Price Prediction API",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.get("/health")
def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert to DataFrame
        input_dict = features.dict()
        df = pd.DataFrame([input_dict])
        
        # Apply label encoding
        for col, le in label_encoders.items():
            if col in df.columns:
                try:
                    df[col] = le.transform(df[col].astype(str))
                except ValueError:
                    # Handle unseen categories
                    df[col] = 0
        
        # Apply scaling
        df_scaled = scaler.transform(df)
        
        # Predict
        prediction = model.predict(df_scaled)[0]
        
        # Calculate confidence interval (simple approach)
        confidence_margin = prediction * 0.1  # 10% margin
        
        return PredictionResponse(
            predicted_price=float(prediction),
            confidence_interval={
                "lower": float(prediction - confidence_margin),
                "upper": float(prediction + confidence_margin)
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.post("/predict_batch")
def predict_batch(features_list: List[HouseFeatures]):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        predictions = []
        for features in features_list:
            input_dict = features.dict()
            df = pd.DataFrame([input_dict])
            
            for col, le in label_encoders.items():
                if col in df.columns:
                    try:
                        df[col] = le.transform(df[col].astype(str))
                    except ValueError:
                        df[col] = 0
            
            df_scaled = scaler.transform(df)
            prediction = model.predict(df_scaled)[0]
            predictions.append(float(prediction))
        
        return {"predictions": predictions}
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
