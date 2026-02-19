import pandas as pd
import yaml
import os

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def ingest_data():
    config = load_config()
    
    print("Loading raw data...")
    # For large files, use chunking
    chunk_size = 100000
    chunks = []
    
    for chunk in pd.read_csv('pp-2023.csv', chunksize=chunk_size):
        chunks.append(chunk)
        print(f"Loaded {len(chunks) * chunk_size} rows...")
    
    df = pd.concat(chunks, ignore_index=True)
    
    # Create directories
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    
    # Save to raw folder
    output_path = config['data']['raw_path']
    df.to_csv(output_path, index=False)
    
    print(f"Data ingested: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nSaved to: {output_path}")
    
    return df

if __name__ == "__main__":
    df = ingest_data()
