#!/usr/bin/env python3
"""
Feature Engineering Module
==========================
Creates time-based features and aggregates booking data for ML model training.

Usage:
    python feature_engineering.py --input data/cleaned_data.csv --output data/features.csv
    python feature_engineering.py --input data/cleaned_data.csv --output data/features.csv --bin-minutes 30
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_time_features(df: pd.DataFrame, time_col: str = 'time_bin') -> pd.DataFrame:
    """Add comprehensive time features to DataFrame."""
    dt = pd.to_datetime(df[time_col])
    
    # Basic time components
    df['hour'] = dt.dt.hour
    df['day_of_week'] = dt.dt.dayofweek  # 0=Monday, 6=Sunday
    df['day_of_week_name'] = dt.dt.day_name()
    df['week_of_year'] = dt.dt.isocalendar().week.astype(int)
    df['month'] = dt.dt.month
    df['year'] = dt.dt.year
    
    # Binary features
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_rush_hour'] = (
        (~df['is_weekend'].astype(bool)) &
        (
            ((df['hour'] >= 7) & (df['hour'] <= 9)) |
            ((df['hour'] >= 17) & (df['hour'] <= 19))
        )
    ).astype(int)
    
    # Cyclical encodings (helps ML understand periodicity)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * (df['month'] - 1) / 12)
    df['month_cos'] = np.cos(2 * np.pi * (df['month'] - 1) / 12)
    
    return df


def aggregate_demand(
    df: pd.DataFrame,
    datetime_col: str = 'pickup_datetime',
    bin_minutes: int = 60,
    zone_col: str = 'zone_id'
) -> pd.DataFrame:
    """
    Aggregate pickup counts into time bins by zone.
    
    Args:
        df: DataFrame with pickup data
        datetime_col: Name of datetime column
        bin_minutes: Size of time bins in minutes
        zone_col: Name of zone column
        
    Returns:
        Aggregated DataFrame with pickup counts per bin per zone
    """
    logger.info(f"Aggregating into {bin_minutes}-minute bins by zone")
    
    df = df.copy()
    
    # Create time bin
    df['time_bin'] = pd.to_datetime(df[datetime_col]).dt.floor(f'{bin_minutes}min')
    
    # Group by time_bin and zone_id
    group_cols = ['time_bin', zone_col]
    
    agg_dict = {datetime_col: 'count'}
    if 'fare_numeric' in df.columns:
        agg_dict['fare_numeric'] = ['mean', 'sum']
    
    agg_df = df.groupby(group_cols).agg(agg_dict).reset_index()
    
    # Flatten column names
    agg_df.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col for col in agg_df.columns]
    
    # Rename count column
    count_col = f'{datetime_col}_count'
    if count_col in agg_df.columns:
        agg_df.rename(columns={count_col: 'pickup_count'}, inplace=True)
    
    # Add time features
    agg_df = create_time_features(agg_df, 'time_bin')
    
    logger.info(f"Aggregated to {len(agg_df):,} records")
    logger.info(f"Pickup count range: {agg_df['pickup_count'].min()} - {agg_df['pickup_count'].max()}")
    
    return agg_df


def main():
    parser = argparse.ArgumentParser(description="Create features for demand modeling")
    parser.add_argument("--input", "-i", required=True, help="Input cleaned CSV file")
    parser.add_argument("--output", "-o", required=True, help="Output features CSV")
    parser.add_argument("--bin-minutes", type=int, default=60, help="Time bin size (default: 60)")
    args = parser.parse_args()

    # Load cleaned data
    df = pd.read_csv(args.input, parse_dates=['pickup_datetime'])
    logger.info(f"Loaded {len(df):,} rows")

    # Aggregate
    agg_df = aggregate_demand(df, bin_minutes=args.bin_minutes)

    # Save
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agg_df.to_csv(out_path, index=False)

    print(f"\n✅ Feature engineering complete!")
    print(f"   Output: {out_path}")
    print(f"   Records: {len(agg_df):,}")
    print(f"   Zones: {agg_df['zone_id'].nunique()}")
    print(f"   Pickup count: min={agg_df['pickup_count'].min()}, max={agg_df['pickup_count'].max()}, mean={agg_df['pickup_count'].mean():.2f}")


if __name__ == "__main__":
    main()
