#!/usr/bin/env python3
"""
Data Preprocessing Module
=========================
Cleans raw iCabbi booking data and extracts zones from UK postcodes.

Usage:
    python data_preprocessing.py --input icabbi_bookings.csv --output data/cleaned_data.csv
"""

import argparse
import logging
import re
from pathlib import Path
from typing import Optional

import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# UK Postcode pattern
UK_POSTCODE_RE = re.compile(r"\b([A-Z]{1,2}\d{1,2}[A-Z]?\s*\d[A-Z]{2})\b", re.IGNORECASE)


def extract_postcode(text: str) -> Optional[str]:
    """Extract and format UK postcode from address string."""
    if not isinstance(text, str):
        return None
    match = UK_POSTCODE_RE.search(text.upper())
    if not match:
        return None
    pc = match.group(1).replace(" ", "")
    return pc[:-3] + " " + pc[-3:]


def outward_postcode(pc: Optional[str]) -> Optional[str]:
    """Get outward code (zone) from full postcode (e.g., 'NR1' from 'NR1 3AB')."""
    if not isinstance(pc, str):
        return None
    return pc.split()[0]


def clean_fare(val) -> Optional[float]:
    """Convert fare string to numeric value."""
    if pd.isna(val):
        return None
    val = str(val).replace("£", "").replace("Â£", "").replace(",", "").strip()
    try:
        return float(val)
    except ValueError:
        return None


def preprocess_file(input_path: str) -> pd.DataFrame:
    """Load and preprocess iCabbi booking data."""
    logger.info(f"Loading {input_path}")
    df = pd.read_csv(input_path, low_memory=False)
    logger.info(f"Rows loaded: {len(df):,}")

    # Rename iCabbi columns to standard names
    rename_map = {
        "PICKUP": "pickup_datetime",
        "ADDR": "pickup_address",
        "DEST": "dropoff_address",
        "FARE": "fare",
    }
    df = df.rename(columns=rename_map)

    # Keep only required columns
    keep_cols = [c for c in rename_map.values() if c in df.columns]
    df = df[keep_cols]

    # Parse datetime (UK format: day first)
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce", dayfirst=True)
    logger.info(f"Valid datetime rows: {df['pickup_datetime'].notna().sum():,}")

    # Extract postcodes and create zone_id from outward code
    df["pickup_postcode"] = df["pickup_address"].apply(extract_postcode)
    df["zone_id"] = df["pickup_postcode"].apply(outward_postcode)
    logger.info(f"Valid zones: {df['zone_id'].notna().sum():,}")

    # Clean fare to numeric
    df["fare_numeric"] = df["fare"].apply(clean_fare)

    # Drop rows with missing datetime or zone
    df = df.dropna(subset=["pickup_datetime", "zone_id"])

    # Final column order
    df = df[[
        "pickup_datetime", "zone_id", "pickup_address", 
        "dropoff_address", "fare", "pickup_postcode", "fare_numeric",
    ]]

    df = df.sort_values("pickup_datetime").reset_index(drop=True)

    logger.info(f"Final: {df.shape[0]:,} rows, {df['zone_id'].nunique()} zones")
    return df


def main():
    parser = argparse.ArgumentParser(description="Preprocess raw iCabbi booking data")
    parser.add_argument("--input", "-i", required=True, help="Input raw CSV file")
    parser.add_argument("--output", "-o", required=True, help="Output cleaned CSV file")
    args = parser.parse_args()

    df = preprocess_file(args.input)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"\n✅ Preprocessing complete!")
    print(f"   Output: {out_path}")
    print(f"   Rows: {len(df):,} | Zones: {df['zone_id'].nunique()}")


if __name__ == "__main__":
    main()
