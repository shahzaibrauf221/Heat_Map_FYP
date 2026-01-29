#!/usr/bin/env python3
"""
Data Preprocessing Module for Pickup Demand Heatmap System
===========================================================
Handles loading, cleaning, and initial processing of the booking dataset.

This module specifically handles datasets with mislabeled columns where
all columns are named 'pickup_datetime' but contain different data.

Usage:
    python data_preprocessing.py --input raw_data.csv --output cleaned_data.csv
"""

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Optional, Dict, Tuple, List
import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Preprocessor for pickup/booking datasets with schema issues.
    
    Handles:
    - Duplicate/mislabeled column names
    - Datetime parsing with multiple formats
    - Postcode extraction from UK addresses
    - Zone ID validation
    """
    
    # Correct column mapping for this specific dataset
    # Discovered through analysis: all columns labeled 'pickup_datetime' 
    # but contain different data
    COLUMN_MAPPING = {
        0: 'pickup_datetime',
        1: 'status',
        2: 'latitude',
        3: 'longitude', 
        4: 'zone_id',
        5: 'pickup_address',
        6: 'dropoff_address',
        7: 'fare',
        8: 'customer_name'
    }
    
    # UK postcode regex pattern
    UK_POSTCODE_PATTERN = re.compile(
        r'([A-Z]{1,2}\d{1,2}[A-Z]?)\s*\d[A-Z]{2}',
        re.IGNORECASE
    )
    
    def __init__(self, filepath: str):
        """
        Initialize preprocessor with path to CSV file.
        
        Args:
            filepath: Path to the input CSV file
        """
        self.filepath = Path(filepath)
        self.df: Optional[pd.DataFrame] = None
        self.raw_columns: List[str] = []
        
    def load_data(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """
        Load CSV with proper handling of duplicate column names.
        
        Args:
            nrows: Optional limit on rows to load (for testing)
            
        Returns:
            DataFrame with properly named columns
        """
        logger.info(f"Loading data from {self.filepath}")
        
        # First, peek at headers to confirm structure
        with open(self.filepath, 'r') as f:
            header_line = f.readline().strip()
        
        self.raw_columns = header_line.split(',')
        logger.info(f"Raw columns detected: {self.raw_columns[:5]}... (total: {len(self.raw_columns)})")
        
        # Check for duplicate column issue
        unique_cols = set(self.raw_columns)
        if len(unique_cols) < len(self.raw_columns):
            logger.warning(f"Duplicate column names detected! {len(self.raw_columns)} columns, "
                          f"only {len(unique_cols)} unique names")
            logger.info("Using positional column mapping to fix schema")
        
        # Load without header, skip first row, use positional indices
        self.df = pd.read_csv(
            self.filepath,
            header=None,
            skiprows=1,
            nrows=nrows,
            low_memory=False
        )
        
        # Apply correct column names
        new_columns = []
        for i in range(len(self.df.columns)):
            if i in self.COLUMN_MAPPING:
                new_columns.append(self.COLUMN_MAPPING[i])
            else:
                new_columns.append(f'unknown_col_{i}')
        
        self.df.columns = new_columns
        
        logger.info(f"Loaded {len(self.df):,} rows with {len(self.df.columns)} columns")
        logger.info(f"Renamed columns: {list(self.df.columns)}")
        
        return self.df
    
    def parse_datetime(
        self,
        datetime_col: str = 'pickup_datetime',
        date_format: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Parse datetime column with robust format detection.
        
        Args:
            datetime_col: Name of datetime column
            date_format: Optional explicit format (auto-detected if None)
            
        Returns:
            DataFrame with parsed datetime
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        logger.info(f"Parsing datetime column: {datetime_col}")
        
        # Sample some values to detect format
        sample = self.df[datetime_col].dropna().head(10).tolist()
        logger.info(f"Sample datetime values: {sample[:3]}")
        
        # Try common formats
        formats_to_try = [
            date_format,  # User-specified
            '%m/%d/%Y %H:%M',  # US format with time (matches our data)
            '%Y-%m-%d %H:%M:%S',  # ISO format
            '%d/%m/%Y %H:%M',  # UK format with time
            '%Y-%m-%d',  # ISO date only
            '%m/%d/%Y',  # US date only
            None  # Let pandas infer
        ]
        
        for fmt in formats_to_try:
            if fmt is None:
                continue
            try:
                self.df[datetime_col] = pd.to_datetime(
                    self.df[datetime_col], 
                    format=fmt,
                    errors='raise'
                )
                logger.info(f"Successfully parsed datetime with format: {fmt}")
                break
            except Exception:
                continue
        else:
            # Fallback: let pandas infer
            logger.warning("Could not match explicit format, using pandas inference")
            self.df[datetime_col] = pd.to_datetime(
                self.df[datetime_col],
                errors='coerce',
                infer_datetime_format=True
            )
        
        # Report parsing results
        null_count = self.df[datetime_col].isna().sum()
        if null_count > 0:
            logger.warning(f"Found {null_count:,} unparseable datetime values "
                          f"({100*null_count/len(self.df):.2f}%)")
        
        return self.df
    
    def extract_postcode_district(
        self,
        address_col: str = 'pickup_address',
        output_col: str = 'postcode_district'
    ) -> pd.DataFrame:
        """
        Extract UK postcode district from address strings.
        
        Postcode district is the outward code (e.g., NR1, NR10, IP18).
        
        Args:
            address_col: Column containing addresses
            output_col: Name for output column
            
        Returns:
            DataFrame with new postcode column
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        def extract(address):
            if pd.isna(address):
                return None
            match = self.UK_POSTCODE_PATTERN.search(str(address).upper())
            if match:
                return match.group(1).upper()
            return None
        
        self.df[output_col] = self.df[address_col].apply(extract)
        
        extracted_count = self.df[output_col].notna().sum()
        logger.info(f"Extracted {extracted_count:,} postcode districts from {address_col} "
                   f"({100*extracted_count/len(self.df):.1f}%)")
        
        return self.df
    
    def parse_fare(
        self,
        fare_col: str = 'fare',
        output_col: str = 'fare_numeric'
    ) -> pd.DataFrame:
        """
        Parse fare column, removing currency symbols.
        
        Args:
            fare_col: Column containing fare strings (e.g., "£16.50")
            output_col: Name for numeric output column
            
        Returns:
            DataFrame with numeric fare column
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        def parse_currency(value):
            if pd.isna(value):
                return None
            # Remove currency symbols and whitespace
            cleaned = re.sub(r'[£$€\s,]', '', str(value))
            try:
                return float(cleaned)
            except ValueError:
                return None
        
        self.df[output_col] = self.df[fare_col].apply(parse_currency)
        
        valid_count = self.df[output_col].notna().sum()
        logger.info(f"Parsed {valid_count:,} numeric fares")
        
        return self.df
    
    def validate_zone_ids(self, zone_col: str = 'zone_id') -> pd.DataFrame:
        """
        Validate and clean zone ID column.
        
        Args:
            zone_col: Column containing zone IDs
            
        Returns:
            DataFrame with validated zone IDs
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Convert to integer, coercing errors
        self.df[zone_col] = pd.to_numeric(self.df[zone_col], errors='coerce')
        
        # Get statistics
        valid_count = self.df[zone_col].notna().sum()
        unique_zones = sorted(self.df[zone_col].dropna().unique())
        
        logger.info(f"Zone ID column validated: {valid_count:,} valid values")
        logger.info(f"Unique zones: {len(unique_zones)} (IDs: {unique_zones[:10]}...)")
        
        return self.df
    
    def clean(
        self,
        drop_datetime_nulls: bool = True,
        drop_zone_nulls: bool = False,
        drop_columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Run full cleaning pipeline.
        
        Args:
            drop_datetime_nulls: Drop rows with invalid datetimes
            drop_zone_nulls: Drop rows with invalid zone IDs
            drop_columns: List of columns to drop (default: drops PII and constants)
            
        Returns:
            Cleaned DataFrame
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        initial_rows = len(self.df)
        
        # Default columns to drop (constants, PII, redundant)
        if drop_columns is None:
            drop_columns = ['status', 'latitude', 'longitude', 'customer_name']
        
        # Drop specified columns
        cols_to_drop = [c for c in drop_columns if c in self.df.columns]
        if cols_to_drop:
            self.df.drop(columns=cols_to_drop, inplace=True)
            logger.info(f"Dropped columns: {cols_to_drop}")
        
        # Drop rows with null datetime
        if drop_datetime_nulls and 'pickup_datetime' in self.df.columns:
            before = len(self.df)
            self.df.dropna(subset=['pickup_datetime'], inplace=True)
            dropped = before - len(self.df)
            if dropped > 0:
                logger.info(f"Dropped {dropped:,} rows with null datetime")
        
        # Drop rows with null zone_id
        if drop_zone_nulls and 'zone_id' in self.df.columns:
            before = len(self.df)
            self.df.dropna(subset=['zone_id'], inplace=True)
            dropped = before - len(self.df)
            if dropped > 0:
                logger.info(f"Dropped {dropped:,} rows with null zone_id")
        
        # Convert zone_id to integer
        if 'zone_id' in self.df.columns:
            self.df['zone_id'] = self.df['zone_id'].astype('Int64')  # Nullable int
        
        final_rows = len(self.df)
        logger.info(f"Cleaning complete: {initial_rows:,} → {final_rows:,} rows "
                   f"({100*final_rows/initial_rows:.1f}% retained)")
        
        return self.df
    
    def save(self, output_path: str) -> None:
        """Save cleaned dataset to CSV."""
        if self.df is None:
            raise ValueError("No data to save.")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.df.to_csv(output_path, index=False)
        logger.info(f"Saved cleaned data to {output_path}")
    
    def get_summary(self) -> Dict:
        """Generate summary statistics about the dataset."""
        if self.df is None:
            return {}
        
        summary = {
            'total_rows': len(self.df),
            'columns': list(self.df.columns),
            'date_range': None,
            'zone_count': None,
            'postcode_count': None
        }
        
        if 'pickup_datetime' in self.df.columns:
            dt = self.df['pickup_datetime']
            summary['date_range'] = {
                'min': str(dt.min()),
                'max': str(dt.max()),
                'days': (dt.max() - dt.min()).days
            }
        
        if 'zone_id' in self.df.columns:
            summary['zone_count'] = int(self.df['zone_id'].nunique())
            summary['zone_distribution'] = self.df['zone_id'].value_counts().to_dict()
        
        if 'postcode_district' in self.df.columns:
            summary['postcode_count'] = int(self.df['postcode_district'].nunique())
        
        return summary


def preprocess_pipeline(
    input_path: str,
    output_path: str,
    nrows: Optional[int] = None,
    extract_postcodes: bool = True
) -> Tuple[pd.DataFrame, Dict]:
    """
    Convenience function to run full preprocessing pipeline.
    
    Args:
        input_path: Path to input CSV
        output_path: Path to save cleaned CSV
        nrows: Optional row limit
        extract_postcodes: Whether to extract postcode districts
        
    Returns:
        Tuple of (cleaned DataFrame, summary dict)
    """
    preprocessor = DataPreprocessor(input_path)
    
    # Run pipeline
    preprocessor.load_data(nrows=nrows)
    preprocessor.parse_datetime()
    preprocessor.validate_zone_ids()
    
    if extract_postcodes:
        preprocessor.extract_postcode_district('pickup_address', 'pickup_postcode')
        preprocessor.extract_postcode_district('dropoff_address', 'dropoff_postcode')
    
    preprocessor.parse_fare()
    preprocessor.clean()
    preprocessor.save(output_path)
    
    return preprocessor.df, preprocessor.get_summary()


def main():
    """CLI entry point for data preprocessing."""
    parser = argparse.ArgumentParser(
        description='Preprocess pickup/booking dataset for heatmap analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python data_preprocessing.py --input raw_data.csv --output cleaned.csv
    python data_preprocessing.py --input data.csv --output clean.csv --nrows 10000
        """
    )
    
    parser.add_argument('--input', '-i', required=True,
                        help='Input CSV file path')
    parser.add_argument('--output', '-o', required=True,
                        help='Output CSV file path')
    parser.add_argument('--nrows', type=int, default=None,
                        help='Limit number of rows (for testing)')
    parser.add_argument('--no-postcodes', action='store_true',
                        help='Skip postcode extraction')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        df, summary = preprocess_pipeline(
            args.input,
            args.output,
            nrows=args.nrows,
            extract_postcodes=not args.no_postcodes
        )
        
        # Print summary
        print("\n" + "="*60)
        print("PREPROCESSING SUMMARY")
        print("="*60)
        print(f"Total rows: {summary['total_rows']:,}")
        print(f"Columns: {summary['columns']}")
        if summary.get('date_range'):
            dr = summary['date_range']
            print(f"Date range: {dr['min']} to {dr['max']} ({dr['days']} days)")
        if summary.get('zone_count'):
            print(f"Unique zones: {summary['zone_count']}")
        if summary.get('postcode_count'):
            print(f"Unique postcodes: {summary['postcode_count']}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
