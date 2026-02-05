#!/usr/bin/env python3
"""
Zone Identifier Module
======================
Creates a reference table of all zones with booking counts and example addresses.

Usage:
    python zone_identifier.py --input data/cleaned_data.csv --output data/zone_reference_table.csv
"""

import argparse
from pathlib import Path
import pandas as pd


def create_zone_reference(input_file: str, output_file: str):
    """Create zone reference table from cleaned data."""
    df = pd.read_csv(input_file)

    if "zone_id" not in df.columns:
        raise ValueError("Input file must contain 'zone_id' column")

    # Build aggregation dictionary
    agg_dict = {"zone_id": ("zone_id", "count")}

    if "pickup_address" in df.columns:
        agg_dict["example_pickup_address"] = ("pickup_address", "first")

    if "pickup_postcode" in df.columns:
        agg_dict["example_pickup_postcode"] = ("pickup_postcode", "first")

    if "dropoff_address" in df.columns:
        agg_dict["example_dropoff_address"] = ("dropoff_address", "first")

    # Aggregate
    zone_table = (
        df.groupby("zone_id")
        .agg(**agg_dict)
        .rename(columns={"zone_id": "total_bookings"})
        .reset_index()
        .sort_values("total_bookings", ascending=False)
    )

    # Save
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    zone_table.to_csv(out_path, index=False)

    print(f"\n✅ Zone reference table created!")
    print(f"   Output: {out_path}")
    print(f"   Total zones: {len(zone_table)}")
    print(f"\nTop 10 zones by bookings:")
    print(zone_table[["zone_id", "total_bookings"]].head(10).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Create zone reference table")
    parser.add_argument("--input", "-i", default="data/cleaned_data.csv",
                        help="Input cleaned CSV file")
    parser.add_argument("--output", "-o", default="data/zone_reference_table.csv",
                        help="Output zone reference CSV")
    args = parser.parse_args()

    create_zone_reference(args.input, args.output)


if __name__ == "__main__":
    main()
