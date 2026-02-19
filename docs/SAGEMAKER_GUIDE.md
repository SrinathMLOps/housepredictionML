# AWS SageMaker Deployment Guide

## Overview
This guide walks you through deploying the house price prediction model to AWS SageMaker for production use.

## Prerequisites
- AWS Account with appropriate permissions
- AWS CLI configured (`aws configure`)
- S3 bucket for model artifacts
- IAM role with SageMaker permissions

## Architecture

```
Local Development (MLflow)
    ↓
Model Training & Validation
    ↓
Export Model to S3
    ↓
SageMaker Endpoint Deployment
    ↓
API Gateway (Optional)
    ↓
Production Traffic
```

## Step-by-Step Deployment

### 1. Setup AWS Credentials

```bash
# Configure AWS CLI
aws configure

# Set your credentials
AWS Access Key ID: [YOUR_KEY]
AWS Secret Access Key: [YOUR_SECRET]
Default region: us-east-1
```

### 2. Create S3 Bucket

```bash
# Create bucket for model artifacts
aws s3 mb s3://house-price-model-artifacts

# Create folder structure
aws s3api put-object --bucket house-price-model-artifacts --key models/
aws s3api put-object --bucket house-price-model-artifacts --key data/
```

### 3. Prepare Model for SageMaker

Create `src/sagemaker_deploy.py`:

```python
import boto3
import sagemaker
from sagemaker.sklearn import SKLearnModel
import joblib
import tarfile
import os

# Initialize SageMaker session
sagemaker_session = sagemaker.Session()
role = 'arn:aws:iam::YOUR_ACCOUNT_ID:role/SageMakerRole'
bucket = 'house-price-model-artifacts'

# Package model
def package_model():
    # Create model.tar.gz
    with tarfile.open('model.tar.gz', 'w:gz') as tar:
        tar.add('models/model.pkl', arcname='model.pkl')
        tar.add('models/scaler.pkl', arcname='scaler.pkl')
        tar.add('models/label_encoders.pkl', arcname='label_encoders.pkl')
    
    # Upload to S3
    model_data = sagemaker_session.upload_data(
        path='model.tar.gz',
        bucket=bucket,
        key_prefix='models'
    )
    
    return model_data

# Deploy model
def deploy_model(model_data):
    sklearn_model = SKLearnModel(
        model_data=model_data,
        role=role,
        entry_point='inference.py',
        framework_version='1.0-1',
        py_version='py3'
    )
    
    predictor = sklearn_model.deploy(
        instance_type='ml.t2.medium',
        initial_instance_count=1,
        endpoint_name='house-price-endpoint'
    )
    
    return predictor

if __name__ == "__main__":
    model_data = package_model()
    predictor = deploy_model(model_data)
    print(f"Endpoint deployed: {predictor.endpoint_name}")
```

### 4. Create Inference Script

Create `src/inference.py`:

```python
import joblib
import numpy as np
import pandas as pd
import json

def model_fn(model_dir):
    """Load model from the model_dir"""
    model = joblib.load(f"{model_dir}/model.pkl")
    scaler = joblib.load(f"{model_dir}/scaler.pkl")
    label_encoders = joblib.load(f"{model_dir}/label_encoders.pkl")
    
    return {
        'model': model,
        'scaler': scaler,
        'label_encoders': label_encoders
    }

def input_fn(request_body, content_type='application/json'):
    """Parse input data"""
    if content_type == 'application/json':
        input_data = json.loads(request_body)
        return pd.DataFrame([input_data])
    else:
        raise ValueError(f"Unsupported content type: {content_type}")

def predict_fn(input_data, model_dict):
    """Make predictions"""
    model = model_dict['model']
    scaler = model_dict['scaler']
    label_encoders = model_dict['label_encoders']
    
    # Apply preprocessing
    for col, le in label_encoders.items():
        if col in input_data.columns:
            try:
                input_data[col] = le.transform(input_data[col].astype(str))
            except ValueError:
                input_data[col] = 0
    
    input_scaled = scaler.transform(input_data)
    predictions = model.predict(input_scaled)
    
    return predictions

def output_fn(prediction, accept='application/json'):
    """Format output"""
    if accept == 'application/json':
        return json.dumps({'predictions': prediction.tolist()})
    else:
        raise ValueError(f"Unsupported accept type: {accept}")
```

### 5. Deploy to SageMaker

```bash
# Run deployment script
python src/sagemaker_deploy.py
```

### 6. Test Endpoint

```python
import boto3
import json

runtime = boto3.client('sagemaker-runtime')

# Test data
payload = {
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

response = runtime.invoke_endpoint(
    EndpointName='house-price-endpoint',
    ContentType='application/json',
    Body=json.dumps(payload)
)

result = json.loads(response['Body'].read().decode())
print(f"Predicted Price: ${result['predictions'][0]:,.2f}")
```

### 7. Setup Auto-Scaling

```python
import boto3

client = boto3.client('application-autoscaling')

# Register scalable target
client.register_scalable_target(
    ServiceNamespace='sagemaker',
    ResourceId='endpoint/house-price-endpoint/variant/AllTraffic',
    ScalableDimension='sagemaker:variant:DesiredInstanceCount',
    MinCapacity=1,
    MaxCapacity=5
)

# Create scaling policy
client.put_scaling_policy(
    PolicyName='house-price-scaling-policy',
    ServiceNamespace='sagemaker',
    ResourceId='endpoint/house-price-endpoint/variant/AllTraffic',
    ScalableDimension='sagemaker:variant:DesiredInstanceCount',
    PolicyType='TargetTrackingScaling',
    TargetTrackingScalingPolicyConfiguration={
        'TargetValue': 70.0,
        'PredefinedMetricSpecification': {
            'PredefinedMetricType': 'SageMakerVariantInvocationsPerInstance'
        }
    }
)
```

### 8. Monitor with CloudWatch

```python
import boto3

cloudwatch = boto3.client('cloudwatch')

# Get endpoint metrics
response = cloudwatch.get_metric_statistics(
    Namespace='AWS/SageMaker',
    MetricName='ModelLatency',
    Dimensions=[
        {'Name': 'EndpointName', 'Value': 'house-price-endpoint'},
        {'Name': 'VariantName', 'Value': 'AllTraffic'}
    ],
    StartTime=datetime.now() - timedelta(hours=1),
    EndTime=datetime.now(),
    Period=300,
    Statistics=['Average', 'Maximum']
)
```

## Cost Optimization

### Instance Types & Pricing (us-east-1)

| Instance Type | vCPU | Memory | Price/Hour | Use Case |
|--------------|------|--------|------------|----------|
| ml.t2.medium | 2 | 4 GB | $0.065 | Development/Testing |
| ml.m5.large | 2 | 8 GB | $0.134 | Low traffic production |
| ml.m5.xlarge | 4 | 16 GB | $0.269 | Medium traffic |
| ml.c5.2xlarge | 8 | 16 GB | $0.476 | High traffic |

### Cost Saving Tips

1. Use Serverless Inference for sporadic traffic
2. Enable auto-scaling to match demand
3. Use Spot instances for training (70% savings)
4. Delete unused endpoints
5. Use SageMaker Savings Plans

## CI/CD Pipeline

### GitHub Actions Workflow

Create `.github/workflows/deploy-sagemaker.yml`:

```yaml
name: Deploy to SageMaker

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v2
    
    - name: Configure AWS credentials
      uses: aws-actions/configure-aws-credentials@v1
      with:
        aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
        aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
        aws-region: us-east-1
    
    - name: Setup Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.10
    
    - name: Install dependencies
      run: pip install -r requirements.txt
    
    - name: Train model
      run: python src/train.py
    
    - name: Deploy to SageMaker
      run: python src/sagemaker_deploy.py
```

## Comparison: MLflow vs SageMaker

| Feature | MLflow | SageMaker |
|---------|--------|-----------|
| Setup Time | 5 minutes | 30-60 minutes |
| Cost | Free (local) | $50-500+/month |
| Scalability | Manual | Auto-scaling |
| Monitoring | Basic | CloudWatch integration |
| Security | Local only | IAM, VPC, encryption |
| Best For | Development | Production |

## Troubleshooting

### Common Issues

1. **Endpoint creation fails**
   - Check IAM role permissions
   - Verify model.tar.gz structure
   - Check CloudWatch logs

2. **High latency**
   - Increase instance size
   - Enable model caching
   - Use batch transform for bulk predictions

3. **Cost overruns**
   - Enable auto-scaling
   - Delete unused endpoints
   - Use Serverless Inference

## Next Steps

1. Setup API Gateway for public access
2. Implement A/B testing with multiple variants
3. Add model monitoring with SageMaker Model Monitor
4. Setup CI/CD pipeline
5. Implement blue-green deployments

## Resources

- [SageMaker Documentation](https://docs.aws.amazon.com/sagemaker/)
- [SageMaker Python SDK](https://sagemaker.readthedocs.io/)
- [SageMaker Examples](https://github.com/aws/amazon-sagemaker-examples)
