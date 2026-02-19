import pandas as pd
import numpy as np
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
import yaml
import json
import os

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def check_drift():
    config = load_config()
    
    print("Loading reference and current data...")
    
    # Load reference data (training data)
    reference_df = pd.read_csv(config['monitoring']['reference_data_path'])
    
    # Load current data (new production data)
    # For demo, we'll use a sample of processed data
    current_df = pd.read_csv(config['data']['processed_path']).sample(1000)
    
    # Remove target column for drift detection
    target_col = config['features']['target']
    if target_col in reference_df.columns:
        reference_df = reference_df.drop(columns=[target_col])
    if target_col in current_df.columns:
        current_df = current_df.drop(columns=[target_col])
    
    # Create drift report
    print("Generating drift report...")
    report = Report(metrics=[
        DataDriftPreset(),
        DataQualityPreset()
    ])
    
    report.run(reference_data=reference_df, current_data=current_df)
    
    # Save report
    os.makedirs('reports', exist_ok=True)
    report.save_html('reports/drift_report.html')
    
    # Extract drift metrics
    drift_results = report.as_dict()
    
    # Check for significant drift
    drift_detected = False
    drifted_features = []
    
    for metric in drift_results.get('metrics', []):
        if 'result' in metric and 'drift_by_columns' in metric['result']:
            for col, drift_info in metric['result']['drift_by_columns'].items():
                if drift_info.get('drift_detected', False):
                    drift_detected = True
                    drifted_features.append(col)
    
    # Save drift summary
    drift_summary = {
        "drift_detected": drift_detected,
        "drifted_features": drifted_features,
        "total_features_checked": len(reference_df.columns),
        "drift_percentage": len(drifted_features) / len(reference_df.columns) * 100
    }
    
    with open('reports/drift_summary.json', 'w') as f:
        json.dump(drift_summary, f, indent=4)
    
    print(f"\n{'='*50}")
    print("Drift Detection Results")
    print(f"{'='*50}")
    print(f"Drift Detected: {drift_detected}")
    print(f"Drifted Features: {len(drifted_features)}")
    if drifted_features:
        print(f"Features: {', '.join(drifted_features)}")
    print(f"Drift Percentage: {drift_summary['drift_percentage']:.2f}%")
    print(f"{'='*50}")
    print(f"\nDetailed report saved to: reports/drift_report.html")
    
    return drift_summary

if __name__ == "__main__":
    drift_summary = check_drift()
