# Data Preparation Guide for pp-2023.csv

## Understanding Your Data File

The `pp-2023.csv` file in your root directory is likely a large dataset. This guide helps you prepare it for the pipeline.

## Step 1: Inspect Your Data

First, let's understand what columns you have:

```python
import pandas as pd

# Read just the first few rows
df = pd.read_csv('pp-2023.csv', nrows=5)
print("Columns:", df.columns.tolist())
print("\nFirst few rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
```

## Step 2: Map Your Columns to Config

Based on your data, update `configs/config.yaml`:

### Example 1: Standard House Price Data

If your CSV has columns like: `price, square_feet, bedrooms, bathrooms, year_built, location`

```yaml
features:
  numerical:
    - square_feet
    - bedrooms
    - bathrooms
    - year_built
  categorical:
    - location
  target: "price"
```

### Example 2: UK Land Registry Data

If your CSV is UK property price data with columns like: `price, date, postcode, property_type, old_new, duration`

```yaml
features:
  numerical:
    - price
  categorical:
    - postcode
    - property_type
    - old_new
    - duration
  target: "price"
```

### Example 3: US Housing Data

If your CSV has: `SalePrice, LotArea, YearBuilt, Neighborhood, HouseStyle, OverallQual`

```yaml
features:
  numerical:
    - LotArea
    - YearBuilt
    - OverallQual
  categorical:
    - Neighborhood
    - HouseStyle
  target: "SalePrice"
```

## Step 3: Handle Large Files

If your file is very large (>50MB), you have options:

### Option A: Sample the Data

Create `src/sample_data.py`:

```python
import pandas as pd

# Read in chunks and sample
chunk_size = 100000
sample_size = 50000

chunks = []
for chunk in pd.read_csv('pp-2023.csv', chunksize=chunk_size):
    chunks.append(chunk)
    if len(chunks) * chunk_size >= sample_size:
        break

df = pd.concat(chunks, ignore_index=True)
df = df.sample(n=sample_size, random_state=42)

# Save sampled data
df.to_csv('pp-2023-sample.csv', index=False)
print(f"Sampled {len(df)} rows")
```

Then update `configs/config.yaml`:
```yaml
data:
  raw_path: "pp-2023-sample.csv"
```

### Option B: Use Chunking in Pipeline

The `src/data_ingest.py` already handles large files with chunking:

```python
# This is already in data_ingest.py
chunk_size = 100000
chunks = []

for chunk in pd.read_csv('pp-2023.csv', chunksize=chunk_size):
    chunks.append(chunk)
    print(f"Loaded {len(chunks) * chunk_size} rows...")

df = pd.concat(chunks, ignore_index=True)
```

### Option C: Filter Relevant Data

If you only need recent data:

```python
import pandas as pd

# Read with date parsing
df = pd.read_csv('pp-2023.csv', parse_dates=['date_column'])

# Filter to 2023 only
df = df[df['date_column'].dt.year == 2023]

# Save filtered data
df.to_csv('pp-2023-filtered.csv', index=False)
```

## Step 4: Common Data Issues

### Issue 1: Missing Target Column

If your data doesn't have a clear "price" column:

```python
# Rename column
df = df.rename(columns={'SalePrice': 'price'})
# or
df = df.rename(columns={'Value': 'price'})
```

### Issue 2: Date Columns

If you have date columns, convert to useful features:

```python
# In feature_engineering.py, add:
df['year'] = pd.to_datetime(df['date']).dt.year
df['month'] = pd.to_datetime(df['date']).dt.month
df['quarter'] = pd.to_datetime(df['date']).dt.quarter
```

### Issue 3: Text Columns

If you have address or description columns:

```python
# Extract useful info
df['has_garage'] = df['description'].str.contains('garage', case=False).astype(int)
df['has_pool'] = df['description'].str.contains('pool', case=False).astype(int)
```

### Issue 4: Categorical with Many Values

If a categorical column has too many unique values (>100):

```python
# Keep only top N categories
top_categories = df['neighborhood'].value_counts().head(20).index
df['neighborhood'] = df['neighborhood'].apply(
    lambda x: x if x in top_categories else 'Other'
)
```

## Step 5: Data Quality Checks

Create `src/data_quality_check.py`:

```python
import pandas as pd

df = pd.read_csv('pp-2023.csv', nrows=10000)

print("="*50)
print("DATA QUALITY REPORT")
print("="*50)

print(f"\n1. Shape: {df.shape}")
print(f"   Rows: {df.shape[0]:,}")
print(f"   Columns: {df.shape[1]}")

print(f"\n2. Missing Values:")
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("   No missing values")

print(f"\n3. Duplicates: {df.duplicated().sum()}")

print(f"\n4. Data Types:")
print(df.dtypes)

print(f"\n5. Numerical Columns Summary:")
print(df.describe())

print(f"\n6. Categorical Columns:")
for col in df.select_dtypes(include=['object']).columns:
    print(f"   {col}: {df[col].nunique()} unique values")

print(f"\n7. Target Variable (if 'price' exists):")
if 'price' in df.columns:
    print(f"   Min: ${df['price'].min():,.2f}")
    print(f"   Max: ${df['price'].max():,.2f}")
    print(f"   Mean: ${df['price'].mean():,.2f}")
    print(f"   Median: ${df['price'].median():,.2f}")
```

Run it:
```bash
python src/data_quality_check.py
```

## Step 6: Create Data Dictionary

Document your columns in `docs/DATA_DICTIONARY.md`:

```markdown
# Data Dictionary

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| price | float | Sale price in USD | 250000 |
| sqft | int | Square footage | 2000 |
| bedrooms | int | Number of bedrooms | 3 |
| bathrooms | float | Number of bathrooms | 2.5 |
| year_built | int | Year constructed | 2010 |
| neighborhood | string | Neighborhood name | Downtown |
```

## Step 7: Validate Pipeline

After updating config, test the pipeline:

```bash
# Test data ingestion
python src/data_ingest.py

# Check output
python -c "import pandas as pd; df = pd.read_csv('data/raw/pp-2023.csv'); print(df.shape); print(df.columns.tolist())"

# Test cleaning
python src/data_cleaning.py

# Test feature engineering
python src/feature_engineering.py
```

## Common Data Formats

### Format 1: Kaggle House Prices
```
Columns: Id, MSSubClass, MSZoning, LotFrontage, LotArea, Street, Alley, 
         LotShape, LandContour, Utilities, LotConfig, LandSlope, Neighborhood,
         Condition1, Condition2, BldgType, HouseStyle, OverallQual, OverallCond,
         YearBuilt, YearRemodAdd, RoofStyle, RoofMatl, Exterior1st, Exterior2nd,
         MasVnrType, MasVnrArea, ExterQual, ExterCond, Foundation, BsmtQual,
         BsmtCond, BsmtExposure, BsmtFinType1, BsmtFinSF1, BsmtFinType2,
         BsmtFinSF2, BsmtUnfSF, TotalBsmtSF, Heating, HeatingQC, CentralAir,
         Electrical, 1stFlrSF, 2ndFlrSF, LowQualFinSF, GrLivArea, BsmtFullBath,
         BsmtHalfBath, FullBath, HalfBath, BedroomAbvGr, KitchenAbvGr,
         KitchenQual, TotRmsAbvGrd, Functional, Fireplaces, FireplaceQu,
         GarageType, GarageYrBlt, GarageFinish, GarageCars, GarageArea,
         GarageQual, GarageCond, PavedDrive, WoodDeckSF, OpenPorchSF,
         EnclosedPorch, 3SsnPorch, ScreenPorch, PoolArea, PoolQC, Fence,
         MiscFeature, MiscVal, MoSold, YrSold, SaleType, SaleCondition, SalePrice

Target: SalePrice
```

### Format 2: UK Land Registry
```
Columns: Transaction unique identifier, Price, Date of Transfer, Postcode,
         Property Type, Old/New, Duration, PAON, SAON, Street, Locality,
         Town/City, District, County, PPD Category Type, Record Status

Target: Price
```

### Format 3: Zillow/Redfin
```
Columns: zpid, price, bedrooms, bathrooms, sqft, lot_size, year_built,
         latitude, longitude, address, city, state, zip_code

Target: price
```

## Next Steps

1. Run data quality check
2. Update config.yaml with your columns
3. Modify feature_engineering.py if needed
4. Run the pipeline
5. Check results in MLflow

## Need Help?

If your data format is different:
1. Share the column names
2. Share first few rows
3. Identify the target variable
4. We'll help you configure the pipeline

## Resources

- Pandas Documentation: https://pandas.pydata.org/docs/
- Data Cleaning Guide: https://realpython.com/python-data-cleaning-numpy-pandas/
- Feature Engineering: https://www.kaggle.com/learn/feature-engineering
