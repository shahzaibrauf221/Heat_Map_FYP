#!/usr/bin/env python3
"""
Feature Engineering Module for Pickup Demand Heatmap System
============================================================
Creates time-based and location-based features for demand modeling.

This module transforms cleaned booking data into features suitable for:
- ML model training
- Temporal heatmap generation
- Zone-based spatial analysis

Usage:
    python feature_engineering.py --input cleaned_data.csv --output features.csv
    python feature_engineering.py --input cleaned.csv --output features.csv --bin-minutes 30
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Creates features for pickup demand modeling and heatmap generation.
    
    Supports:
    - Temporal features (hour, day, week, month, cyclical encodings)
    - Aggregation into time bins
    - Zone-based grouping
    - Heatmap matrix generation
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        datetime_col: str = 'pickup_datetime'
    ):
        """
        Initialize with cleaned DataFrame.
        
        Args:
            df: Cleaned DataFrame with datetime column
            datetime_col: Name of the datetime column
        """
        self.df = df.copy()
        self.datetime_col = datetime_col
        
        # Ensure datetime is parsed
        if not pd.api.types.is_datetime64_any_dtype(self.df[self.datetime_col]):
            self.df[self.datetime_col] = pd.to_datetime(self.df[self.datetime_col])
        
        logger.info(f"Initialized FeatureEngineer with {len(self.df):,} rows")
    
    def create_time_features(self) -> pd.DataFrame:
        """
        Create comprehensive time-based features.
        
        Features created:
        - hour (0-23)
        - day_of_week (0=Monday, 6=Sunday)
        - day_of_month (1-31)
        - week_of_year (1-53)
        - month (1-12)
        - year
        - quarter (1-4)
        - is_weekend (0/1)
        - is_rush_hour (0/1)
        - is_night (0/1)
        - time_period (categorical)
        - Cyclical encodings (sin/cos for hour, day, month)
        
        Returns:
            DataFrame with added time features
        """
        dt = self.df[self.datetime_col]
        
        # Basic time components
        self.df['hour'] = dt.dt.hour
        self.df['day_of_week'] = dt.dt.dayofweek  # 0=Monday, 6=Sunday
        self.df['day_of_week_name'] = dt.dt.day_name()
        self.df['day_of_month'] = dt.dt.day
        self.df['week_of_year'] = dt.dt.isocalendar().week.astype(int)
        self.df['month'] = dt.dt.month
        self.df['month_name'] = dt.dt.month_name()
        self.df['year'] = dt.dt.year
        self.df['quarter'] = dt.dt.quarter
        
        # Derived binary features
        self.df['is_weekend'] = (self.df['day_of_week'] >= 5).astype(int)
        
        # Rush hour: 7-9 AM and 5-7 PM on weekdays
        self.df['is_rush_hour'] = (
            (~self.df['is_weekend'].astype(bool)) &
            (
                ((self.df['hour'] >= 7) & (self.df['hour'] <= 9)) |
                ((self.df['hour'] >= 17) & (self.df['hour'] <= 19))
            )
        ).astype(int)
        
        # Night hours: 10 PM - 6 AM
        self.df['is_night'] = (
            (self.df['hour'] >= 22) | (self.df['hour'] <= 5)
        ).astype(int)
        
        # Time of day categories
        def get_time_period(hour):
            if 5 <= hour < 9:
                return 'early_morning'
            elif 9 <= hour < 12:
                return 'morning'
            elif 12 <= hour < 14:
                return 'midday'
            elif 14 <= hour < 17:
                return 'afternoon'
            elif 17 <= hour < 20:
                return 'evening'
            elif 20 <= hour < 23:
                return 'night'
            else:
                return 'late_night'
        
        self.df['time_period'] = self.df['hour'].apply(get_time_period)
        
        # Cyclical encoding (helps ML models understand periodicity)
        # Hour: 24-hour cycle
        self.df['hour_sin'] = np.sin(2 * np.pi * self.df['hour'] / 24)
        self.df['hour_cos'] = np.cos(2 * np.pi * self.df['hour'] / 24)
        
        # Day of week: 7-day cycle
        self.df['dow_sin'] = np.sin(2 * np.pi * self.df['day_of_week'] / 7)
        self.df['dow_cos'] = np.cos(2 * np.pi * self.df['day_of_week'] / 7)
        
        # Month: 12-month cycle
        self.df['month_sin'] = np.sin(2 * np.pi * self.df['month'] / 12)
        self.df['month_cos'] = np.cos(2 * np.pi * self.df['month'] / 12)
        
        # Day of year for seasonal patterns
        self.df['day_of_year'] = dt.dt.dayofyear
        self.df['doy_sin'] = np.sin(2 * np.pi * self.df['day_of_year'] / 365)
        self.df['doy_cos'] = np.cos(2 * np.pi * self.df['day_of_year'] / 365)
        
        logger.info("Created time features: hour, day_of_week, month, year, "
                   "is_weekend, is_rush_hour, is_night, time_period, "
                   "cyclical encodings (sin/cos)")
        
        return self.df
    
    def aggregate_demand(
        self,
        bin_minutes: int = 60,
        group_by_zone: bool = True,
        zone_col: str = 'zone_id',
        include_postcode: bool = False,
        postcode_col: str = 'pickup_postcode'
    ) -> pd.DataFrame:
        """
        Aggregate pickup counts into time bins, optionally by zone.
        
        Args:
            bin_minutes: Size of time bins in minutes (15, 30, 60, etc.)
            group_by_zone: Whether to group by zone_id
            zone_col: Name of zone column
            include_postcode: Whether to include postcode grouping
            postcode_col: Name of postcode column
            
        Returns:
            Aggregated DataFrame with pickup counts per bin
        """
        logger.info(f"Aggregating demand into {bin_minutes}-minute bins")
        
        # Create time bin column
        bin_freq = f'{bin_minutes}min'
        self.df['time_bin'] = self.df[self.datetime_col].dt.floor(bin_freq)
        
        # Define groupby columns
        group_cols = ['time_bin']
        
        if group_by_zone and zone_col in self.df.columns:
            group_cols.append(zone_col)
            logger.info(f"Grouping by zone: {zone_col}")
        
        if include_postcode and postcode_col in self.df.columns:
            group_cols.append(postcode_col)
            logger.info(f"Grouping by postcode: {postcode_col}")
        
        # Aggregate
        agg_dict = {
            self.datetime_col: 'count'  # Count pickups per bin
        }
        
        # Add fare aggregation if available
        if 'fare_numeric' in self.df.columns:
            agg_dict['fare_numeric'] = ['mean', 'sum']
        
        agg_df = self.df.groupby(group_cols).agg(agg_dict).reset_index()
        
        # Flatten column names
        agg_df.columns = [
            '_'.join(col).strip('_') if isinstance(col, tuple) else col 
            for col in agg_df.columns
        ]
        
        # Rename count column
        count_col = f'{self.datetime_col}_count'
        if count_col in agg_df.columns:
            agg_df.rename(columns={count_col: 'pickup_count'}, inplace=True)
        
        # Re-create time features on aggregated data
        dt = agg_df['time_bin']
        agg_df['hour'] = dt.dt.hour
        agg_df['day_of_week'] = dt.dt.dayofweek
        agg_df['day_of_week_name'] = dt.dt.day_name()
        agg_df['week_of_year'] = dt.dt.isocalendar().week.astype(int)
        agg_df['month'] = dt.dt.month
        agg_df['year'] = dt.dt.year
        agg_df['is_weekend'] = (agg_df['day_of_week'] >= 5).astype(int)
        agg_df['is_rush_hour'] = (
            (~agg_df['is_weekend'].astype(bool)) &
            (
                ((agg_df['hour'] >= 7) & (agg_df['hour'] <= 9)) |
                ((agg_df['hour'] >= 17) & (agg_df['hour'] <= 19))
            )
        ).astype(int)
        
        # Cyclical features
        agg_df['hour_sin'] = np.sin(2 * np.pi * agg_df['hour'] / 24)
        agg_df['hour_cos'] = np.cos(2 * np.pi * agg_df['hour'] / 24)
        agg_df['dow_sin'] = np.sin(2 * np.pi * agg_df['day_of_week'] / 7)
        agg_df['dow_cos'] = np.cos(2 * np.pi * agg_df['day_of_week'] / 7)
        agg_df['month_sin'] = np.sin(2 * np.pi * agg_df['month'] / 12)
        agg_df['month_cos'] = np.cos(2 * np.pi * agg_df['month'] / 12)
        
        logger.info(f"Aggregated to {len(agg_df):,} records")
        logger.info(f"Pickup count range: {agg_df['pickup_count'].min()} - {agg_df['pickup_count'].max()}")
        logger.info(f"Mean pickups per bin: {agg_df['pickup_count'].mean():.2f}")
        
        return agg_df
    
    def create_heatmap_matrix(
        self,
        agg_df: Optional[pd.DataFrame] = None,
        row_col: str = 'day_of_week',
        col_col: str = 'hour',
        value_col: str = 'pickup_count',
        agg_func: str = 'mean',
        zone_filter: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Create a pivot table suitable for heatmap visualization.
        
        Args:
            agg_df: Aggregated DataFrame (uses self.df if None)
            row_col: Column for heatmap rows (e.g., 'day_of_week')
            col_col: Column for heatmap columns (e.g., 'hour')
            value_col: Column to aggregate (e.g., 'pickup_count')
            agg_func: Aggregation function ('mean', 'sum', 'median')
            zone_filter: Optional zone_id to filter by
            
        Returns:
            Pivot table as DataFrame
        """
        data = agg_df if agg_df is not None else self.df
        
        # Apply zone filter if specified
        if zone_filter is not None and 'zone_id' in data.columns:
            data = data[data['zone_id'] == zone_filter]
            logger.info(f"Filtered to zone {zone_filter}: {len(data):,} records")
        
        # Create pivot table
        pivot = data.pivot_table(
            values=value_col,
            index=row_col,
            columns=col_col,
            aggfunc=agg_func,
            fill_value=0
        )
        
        # Sort index properly for day_of_week
        if row_col == 'day_of_week':
            pivot = pivot.reindex(range(7))
        
        # Sort columns for hour
        if col_col == 'hour':
            pivot = pivot.reindex(columns=range(24))
        
        logger.info(f"Created heatmap matrix: {pivot.shape[0]} rows × {pivot.shape[1]} cols")
        
        return pivot
    
    def create_zone_hour_matrix(
        self,
        agg_df: pd.DataFrame,
        zone_col: str = 'zone_id',
        value_col: str = 'pickup_count',
        agg_func: str = 'mean'
    ) -> pd.DataFrame:
        """
        Create zone × hour heatmap matrix for spatial analysis.
        
        Args:
            agg_df: Aggregated DataFrame with zone_id and hour
            zone_col: Zone column name
            value_col: Value to aggregate
            agg_func: Aggregation function
            
        Returns:
            Pivot table: zone × hour
        """
        if zone_col not in agg_df.columns:
            raise ValueError(f"Column '{zone_col}' not found in data")
        
        pivot = agg_df.pivot_table(
            values=value_col,
            index=zone_col,
            columns='hour',
            aggfunc=agg_func,
            fill_value=0
        )
        
        # Sort columns by hour
        pivot = pivot.reindex(columns=range(24))
        
        logger.info(f"Created zone×hour matrix: {pivot.shape[0]} zones × {pivot.shape[1]} hours")
        
        return pivot
    
    def get_feature_columns(self) -> Dict[str, List[str]]:
        """
        Get lists of feature columns by category.
        
        Returns:
            Dictionary with 'temporal', 'cyclical', 'categorical' keys
        """
        return {
            'temporal': [
                'hour', 'day_of_week', 'day_of_month', 'week_of_year',
                'month', 'year', 'quarter', 'is_weekend', 'is_rush_hour', 'is_night'
            ],
            'cyclical': [
                'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
                'month_sin', 'month_cos', 'doy_sin', 'doy_cos'
            ],
            'categorical': ['day_of_week_name', 'month_name', 'time_period'],
            'spatial': ['zone_id', 'pickup_postcode', 'dropoff_postcode']
        }


def engineer_features(
    input_path: str,
    output_path: str,
    bin_minutes: int = 60,
    group_by_zone: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to run feature engineering pipeline.
    
    Args:
        input_path: Path to cleaned CSV
        output_path: Path to save aggregated features
        bin_minutes: Time bin size in minutes
        group_by_zone: Whether to group by zone_id
        
    Returns:
        Tuple of (full featured df, aggregated df)
    """
    # Load cleaned data
    df = pd.read_csv(input_path, parse_dates=['pickup_datetime'])
    logger.info(f"Loaded {len(df):,} rows from {input_path}")
    
    # Create features
    engineer = FeatureEngineer(df, datetime_col='pickup_datetime')
    engineer.create_time_features()
    
    # Aggregate
    agg_df = engineer.aggregate_demand(
        bin_minutes=bin_minutes,
        group_by_zone=group_by_zone
    )
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    agg_df.to_csv(output_path, index=False)
    logger.info(f"Saved aggregated features to {output_path}")
    
    return engineer.df, agg_df


def main():
    """CLI entry point for feature engineering."""
    parser = argparse.ArgumentParser(
        description='Create features for pickup demand modeling',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python feature_engineering.py --input cleaned.csv --output features.csv
    python feature_engineering.py --input cleaned.csv --output features.csv --bin-minutes 30
    python feature_engineering.py --input cleaned.csv --output features.csv --no-zone-grouping
        """
    )
    
    parser.add_argument('--input', '-i', required=True,
                        help='Input cleaned CSV file')
    parser.add_argument('--output', '-o', required=True,
                        help='Output aggregated features CSV')
    parser.add_argument('--bin-minutes', type=int, default=60,
                        help='Time bin size in minutes (default: 60)')
    parser.add_argument('--no-zone-grouping', action='store_true',
                        help='Disable grouping by zone_id')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        full_df, agg_df = engineer_features(
            args.input,
            args.output,
            bin_minutes=args.bin_minutes,
            group_by_zone=not args.no_zone_grouping
        )
        
        # Print summary
        print("\n" + "="*60)
        print("FEATURE ENGINEERING SUMMARY")
        print("="*60)
        print(f"Time bin size: {args.bin_minutes} minutes")
        print(f"Aggregated records: {len(agg_df):,}")
        print(f"Columns: {list(agg_df.columns)}")
        print(f"\nPickup count statistics:")
        print(f"  Min: {agg_df['pickup_count'].min()}")
        print(f"  Max: {agg_df['pickup_count'].max()}")
        print(f"  Mean: {agg_df['pickup_count'].mean():.2f}")
        print(f"  Std: {agg_df['pickup_count'].std():.2f}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == '__main__':
    main()
