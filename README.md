# 🚖 Pickup Demand Heatmap System

A complete ML pipeline for analyzing and visualizing pickup demand patterns from booking/taxi data.

## 📊 Features

- **Data Preprocessing**: Handles datasets with duplicate/mislabeled column names
- **Feature Engineering**: Creates comprehensive time-based features
- **ML Training**: Supports multiple model types (Random Forest, Gradient Boosting, XGBoost, LightGBM)
- **Prediction**: Generate demand forecasts for any date range
- **Visualization**: Temporal, zone-based, and comparison heatmaps

## 🗂️ Project Structure

```
pickup_heatmap/
├── data_preprocessing.py   # Clean raw data, fix column names
├── feature_engineering.py  # Create time features, aggregate demand
├── train_model.py          # Train/load ML models
├── predict.py              # Generate predictions
├── heatmap_visualization.py # Create heatmap visualizations
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Full Pipeline (End-to-End)

```bash
# Step 1: Preprocess raw data
python data_preprocessing.py \
    --input /path/to/processed_bookings_fast.csv \
    --output data/cleaned_data.csv

# Step 2: Create features
python feature_engineering.py \
    --input data/cleaned_data.csv \
    --output data/features.csv \
    --bin-minutes 60

# Step 3: Train model
python train_model.py \
    --input data/features.csv \
    --output models/demand_model.pkl \
    --train

# Step 4: Generate heatmaps
python heatmap_visualization.py \
    --input data/features.csv \
    --type all \
    --output-dir heatmaps/
```

## 📖 Detailed Usage

### Data Preprocessing

Fixes the duplicate column name issue and extracts proper fields:

```bash
# Basic usage
python data_preprocessing.py --input raw_data.csv --output cleaned.csv

# With row limit (for testing)
python data_preprocessing.py --input raw_data.csv --output cleaned.csv --nrows 10000

# Skip postcode extraction
python data_preprocessing.py --input raw_data.csv --output cleaned.csv --no-postcodes
```

**What it does:**
- Detects duplicate column names (all named `pickup_datetime`)
- Maps columns to correct names: datetime, zone_id, addresses, fare
- Parses datetime with robust format detection
- Extracts UK postcode districts from addresses
- Removes constant/PII columns

### Feature Engineering

Creates time features and aggregates demand:

```bash
# Default: 1-hour bins with zone grouping
python feature_engineering.py --input cleaned.csv --output features.csv

# 30-minute bins
python feature_engineering.py --input cleaned.csv --output features.csv --bin-minutes 30

# Without zone grouping (temporal-only)
python feature_engineering.py --input cleaned.csv --output features.csv --no-zone-grouping
```

**Features created:**
- `hour`, `day_of_week`, `month`, `year`
- `is_weekend`, `is_rush_hour`, `is_night`
- Cyclical encodings (`hour_sin`, `hour_cos`, etc.)
- `pickup_count` (aggregated demand per bin)

### Model Training

Train a new model or load an existing one:

```bash
# Train new Random Forest model
python train_model.py --input features.csv --output models/model.pkl --train

# Train with different algorithms
python train_model.py --input features.csv --output models/gb_model.pkl --train --model gradient_boosting
python train_model.py --input features.csv --output models/xgb_model.pkl --train --model xgboost

# Train temporal-only model (no zone features)
python train_model.py --input features.csv --output models/temporal_model.pkl --train --no-zone

# Load existing model
python train_model.py --input features.csv --load-model models/model.pkl
```

**Model options:**
- `random_forest` (default) - Fast, interpretable
- `gradient_boosting` - Good balance
- `xgboost` - Best performance (requires xgboost package)
- `lightgbm` - Fast for large datasets (requires lightgbm package)
- `ridge` - Linear baseline

### Prediction

Generate demand predictions:

```bash
# Predict for a date range
python predict.py \
    --model models/model.pkl \
    --start 2026-01-01 \
    --end 2026-01-07 \
    --output predictions.csv

# Predict for specific zones
python predict.py \
    --model models/model.pkl \
    --start 2026-01-01 \
    --end 2026-01-02 \
    --zones 4 8 12 19 \
    --output zone_predictions.csv

# Compare with actual data
python predict.py \
    --model models/model.pkl \
    --input features.csv \
    --compare \
    --output comparison.csv
```

### Heatmap Visualization

Generate various heatmap types:

```bash
# Temporal heatmap (Hour × Day of Week)
python heatmap_visualization.py \
    --input features.csv \
    --type temporal \
    --output heatmaps/temporal.png

# Zone heatmap (Zone × Hour)
python heatmap_visualization.py \
    --input features.csv \
    --type zone \
    --output heatmaps/zone.png

# Monthly heatmap (Month × Hour)
python heatmap_visualization.py \
    --input features.csv \
    --type monthly \
    --output heatmaps/monthly.png

# Comparison heatmap (Actual vs Predicted)
python heatmap_visualization.py \
    --input predictions.csv \
    --type comparison \
    --output heatmaps/comparison.png

# Interactive heatmap (HTML/Plotly)
python heatmap_visualization.py \
    --input features.csv \
    --type interactive \
    --output heatmaps/interactive.html

# Generate ALL heatmaps
python heatmap_visualization.py \
    --input features.csv \
    --type all \
    --output-dir heatmaps/
```

## 📈 Dataset Information

Your dataset (`processed_bookings_fast.csv`) contains:

| Field | Description | Usable |
|-------|-------------|--------|
| Column 0 | Pickup datetime | ✅ Yes |
| Column 1 | Status (always "complete") | ❌ No |
| Column 2 | Latitude (constant) | ❌ No |
| Column 3 | Longitude (constant) | ❌ No |
| Column 4 | Zone ID (0-19) | ✅ Yes |
| Column 5 | Pickup address | ✅ Postcode extraction |
| Column 6 | Dropoff address | ✅ Postcode extraction |
| Column 7 | Fare (£) | ✅ Optional |
| Column 8 | Customer name | ❌ PII - dropped |

**Summary:**
- 33,859 bookings
- 2 years of data (Jan 2024 - Jan 2026)
- 20 zones (ID 0-19)
- 61 UK postcode districts (NR1, NR2, etc.)

## 🗺️ Heatmap Types

### 1. Temporal Heatmap
Shows pickup demand patterns by hour and day of week.
- **Rows**: Days (Monday → Sunday)
- **Columns**: Hours (00:00 → 23:00)
- **Values**: Average pickup count

### 2. Zone Heatmap
Shows demand distribution across zones by hour.
- **Rows**: Zone IDs (0-19)
- **Columns**: Hours (00:00 → 23:00)
- **Values**: Average pickup count

### 3. Monthly Heatmap
Shows seasonal patterns.
- **Rows**: Months (Jan → Dec)
- **Columns**: Hours
- **Values**: Average pickup count

### 4. Comparison Heatmap
Side-by-side actual vs predicted with error visualization.

## 🎯 Model Performance

Expected metrics (Random Forest with zone features):

| Metric | Train | Test |
|--------|-------|------|
| MAE | ~0.5 | ~0.6 |
| RMSE | ~0.8 | ~1.0 |
| R² | ~0.75 | ~0.70 |

## 🔧 Advanced Options

### Using XGBoost/LightGBM

```bash
# Install optional dependencies
pip install xgboost lightgbm

# Train with XGBoost
python train_model.py --input features.csv --output models/xgb.pkl --train --model xgboost
```

### Custom Time Bins

```bash
# 15-minute bins (more granular)
python feature_engineering.py --input cleaned.csv --output features_15m.csv --bin-minutes 15

# 2-hour bins (less granular)
python feature_engineering.py --input cleaned.csv --output features_2h.csv --bin-minutes 120
```

### Temporal-Only Analysis

If you want to analyze just time patterns without zones:

```bash
# Create features without zone grouping
python feature_engineering.py --input cleaned.csv --output temporal_features.csv --no-zone-grouping

# Train temporal-only model
python train_model.py --input temporal_features.csv --output models/temporal.pkl --train --no-zone
```

## 📝 Notes

1. **Column Names**: Your dataset has all columns named `pickup_datetime`. The preprocessing script automatically detects and fixes this.

2. **Lat/Lon**: The latitude and longitude columns contain constant values (city centroid), so they can't be used for spatial mapping. Zone IDs are used instead.

3. **Postcodes**: UK postcodes are extracted from addresses for additional geographic analysis (61 unique districts like NR1, NR3, etc.).

4. **Date Format**: The dataset uses US date format (M/D/YYYY H:MM). This is handled automatically.

## 📜 License

MIT License - Feel free to use and modify.

## 🐛 Troubleshooting

**"No module named 'seaborn'"**
```bash
pip install seaborn
```

**"XGBoost not installed"**
```bash
pip install xgboost
```

**"Zone column not found"**
Make sure you ran preprocessing first, or use `--no-zone` flag.

**Heatmap looks empty**
Check that your features.csv has data by running:
```bash
python -c "import pandas as pd; print(pd.read_csv('features.csv').describe())"
```
