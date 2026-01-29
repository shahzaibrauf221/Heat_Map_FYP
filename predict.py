#!/usr/bin/env python3
"""
Prediction Module for Pickup Demand Heatmap System
===================================================
Generates demand predictions for specified date ranges and zones.

Usage:
    # Predict for a specific date range
    python predict.py --model models/model.pkl --start 2026-01-01 --end 2026-01-07

    # Predict and compare with actual data
    python predict.py --model models/model.pkl --input features.csv --output predictions.csv
"""

import argparse
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List

import pandas as pd
import numpy as np

# Import from local modules
from train_model import DemandPredictor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DemandForecaster:
    """
    Generate demand forecasts using trained models.
    
    Supports:
    - Prediction for arbitrary date ranges
    - Zone-level predictions
    - Comparison with actual data
    """
    
    def __init__(self, model_path: str):
        """
        Initialize forecaster with a trained model.
        
        Args:
            model_path: Path to saved model file (.pkl)
        """
        self.predictor = DemandPredictor.load(model_path)
        self.zones: Optional[List[int]] = None
        
        # Extract zone information if available
        if self.predictor.zone_encoder is not None:
            self.zones = list(self.predictor.zone_encoder.classes_)
            logger.info(f"Model supports {len(self.zones)} zones: {self.zones}")
    
    def generate_time_features(
        self,
        start_date: str,
        end_date: str,
        freq_minutes: int = 60,
        zones: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Generate a DataFrame with time features for prediction.
        
        Args:
            start_date: Start date (YYYY-MM-DD or YYYY-MM-DD HH:MM)
            end_date: End date (YYYY-MM-DD or YYYY-MM-DD HH:MM)
            freq_minutes: Time bin frequency in minutes
            zones: List of zone IDs (uses all zones if None)
            
        Returns:
            DataFrame with time features ready for prediction
        """
        # Parse dates
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        
        logger.info(f"Generating features for {start} to {end}")
        
        # Generate time bins
        time_bins = pd.date_range(
            start=start,
            end=end,
            freq=f'{freq_minutes}min'
        )
        
        logger.info(f"Generated {len(time_bins)} time bins")
        
        # Use provided zones or model's zones
        if zones is None:
            zones = self.zones if self.zones else [0]
        
        # Create rows for each time bin × zone combination
        rows = []
        for time_bin in time_bins:
            for zone_id in zones:
                rows.append({
                    'time_bin': time_bin,
                    'zone_id': zone_id
                })
        
        df = pd.DataFrame(rows)
        
        # Add time features
        dt = df['time_bin']
        df['hour'] = dt.dt.hour
        df['day_of_week'] = dt.dt.dayofweek
        df['day_of_week_name'] = dt.dt.day_name()
        df['week_of_year'] = dt.dt.isocalendar().week.astype(int)
        df['month'] = dt.dt.month
        df['year'] = dt.dt.year
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_rush_hour'] = (
            (~df['is_weekend'].astype(bool)) &
            (
                ((df['hour'] >= 7) & (df['hour'] <= 9)) |
                ((df['hour'] >= 17) & (df['hour'] <= 19))
            )
        ).astype(int)
        
        # Cyclical features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        logger.info(f"Generated {len(df)} feature rows ({len(time_bins)} bins × {len(zones)} zones)")
        
        return df
    
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate predictions for DataFrame with features.
        
        Args:
            df: DataFrame with time features
            
        Returns:
            DataFrame with 'predicted_demand' column added
        """
        predictions = self.predictor.predict(df)
        df = df.copy()
        df['predicted_demand'] = predictions
        
        logger.info(f"Generated {len(predictions)} predictions")
        logger.info(f"Demand range: {predictions.min():.1f} - {predictions.max():.1f}")
        
        return df
    
    def predict_range(
        self,
        start_date: str,
        end_date: str,
        freq_minutes: int = 60,
        zones: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Generate predictions for a date range.
        
        Args:
            start_date: Start date
            end_date: End date
            freq_minutes: Time bin frequency
            zones: Optional zone filter
            
        Returns:
            DataFrame with predictions
        """
        df = self.generate_time_features(
            start_date, end_date, freq_minutes, zones
        )
        return self.predict(df)
    
    def compare_with_actual(
        self,
        predictions_df: pd.DataFrame,
        actual_df: pd.DataFrame,
        merge_cols: List[str] = ['time_bin', 'zone_id']
    ) -> pd.DataFrame:
        """
        Compare predictions with actual data.
        
        Args:
            predictions_df: DataFrame with predictions
            actual_df: DataFrame with actual pickup_count
            merge_cols: Columns to merge on
            
        Returns:
            DataFrame with both predicted and actual values
        """
        # Ensure matching types
        for col in merge_cols:
            if col in predictions_df.columns and col in actual_df.columns:
                if col == 'time_bin':
                    predictions_df[col] = pd.to_datetime(predictions_df[col])
                    actual_df[col] = pd.to_datetime(actual_df[col])
        
        # Merge
        merged = predictions_df.merge(
            actual_df[merge_cols + ['pickup_count']],
            on=merge_cols,
            how='left'
        )
        
        # Calculate error
        merged['error'] = merged['predicted_demand'] - merged['pickup_count']
        merged['abs_error'] = merged['error'].abs()
        
        # Summary statistics
        valid_rows = merged['pickup_count'].notna()
        if valid_rows.sum() > 0:
            mae = merged.loc[valid_rows, 'abs_error'].mean()
            rmse = np.sqrt((merged.loc[valid_rows, 'error'] ** 2).mean())
            logger.info(f"Comparison metrics - MAE: {mae:.2f}, RMSE: {rmse:.2f}")
        
        return merged
    
    def aggregate_predictions(
        self,
        df: pd.DataFrame,
        group_by: str = 'hour',
        zone_filter: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Aggregate predictions by specified grouping.
        
        Args:
            df: DataFrame with predictions
            group_by: Column to group by ('hour', 'day_of_week', etc.)
            zone_filter: Optional zone to filter
            
        Returns:
            Aggregated DataFrame
        """
        data = df.copy()
        
        if zone_filter is not None and 'zone_id' in data.columns:
            data = data[data['zone_id'] == zone_filter]
        
        agg_df = data.groupby(group_by).agg({
            'predicted_demand': ['mean', 'sum', 'std', 'min', 'max']
        }).reset_index()
        
        # Flatten column names
        agg_df.columns = [
            f'{a}_{b}' if b else a 
            for a, b in agg_df.columns
        ]
        
        return agg_df


def main():
    """CLI entry point for prediction."""
    parser = argparse.ArgumentParser(
        description='Generate demand predictions using trained model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Predict for a week
    python predict.py --model models/model.pkl --start 2026-01-01 --end 2026-01-07 --output predictions.csv

    # Predict for specific zones
    python predict.py --model models/model.pkl --start 2026-01-01 --end 2026-01-02 --zones 4 8 12

    # Compare predictions with actual data
    python predict.py --model models/model.pkl --input features.csv --compare --output comparison.csv
        """
    )
    
    parser.add_argument('--model', '-m', required=True,
                        help='Path to trained model (.pkl)')
    parser.add_argument('--output', '-o', default='predictions.csv',
                        help='Output CSV path (default: predictions.csv)')
    
    # Date range options
    parser.add_argument('--start', '-s',
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', '-e',
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--freq-minutes', type=int, default=60,
                        help='Prediction frequency in minutes (default: 60)')
    parser.add_argument('--zones', type=int, nargs='+',
                        help='Specific zones to predict (default: all)')
    
    # Input data options
    parser.add_argument('--input', '-i',
                        help='Input features CSV (for comparison)')
    parser.add_argument('--compare', action='store_true',
                        help='Compare predictions with actual values')
    
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize forecaster
        forecaster = DemandForecaster(args.model)
        
        if args.start and args.end:
            # Generate predictions for date range
            predictions_df = forecaster.predict_range(
                args.start,
                args.end,
                freq_minutes=args.freq_minutes,
                zones=args.zones
            )
            
            # Optionally compare with actual data
            if args.compare and args.input:
                actual_df = pd.read_csv(args.input, parse_dates=['time_bin'])
                predictions_df = forecaster.compare_with_actual(
                    predictions_df, actual_df
                )
        
        elif args.input:
            # Predict on input data
            df = pd.read_csv(args.input, parse_dates=['time_bin'])
            predictions_df = forecaster.predict(df)
            
            # Add comparison if actual data exists
            if args.compare and 'pickup_count' in df.columns:
                predictions_df['actual_count'] = df['pickup_count']
                predictions_df['error'] = predictions_df['predicted_demand'] - predictions_df['actual_count']
                predictions_df['abs_error'] = predictions_df['error'].abs()
        
        else:
            parser.error("Either --start/--end or --input is required")
            return
        
        # Save predictions
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_df.to_csv(output_path, index=False)
        logger.info(f"Saved predictions to {output_path}")
        
        # Print summary
        print("\n" + "="*60)
        print("PREDICTION SUMMARY")
        print("="*60)
        print(f"Total predictions: {len(predictions_df):,}")
        print(f"Demand range: {predictions_df['predicted_demand'].min():.1f} - "
              f"{predictions_df['predicted_demand'].max():.1f}")
        print(f"Mean predicted demand: {predictions_df['predicted_demand'].mean():.2f}")
        
        if 'pickup_count' in predictions_df.columns or 'actual_count' in predictions_df.columns:
            actual_col = 'pickup_count' if 'pickup_count' in predictions_df.columns else 'actual_count'
            mae = predictions_df['abs_error'].mean()
            print(f"\nComparison with actual:")
            print(f"  MAE: {mae:.2f}")
        
        print(f"\nOutput saved to: {output_path}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == '__main__':
    main()
