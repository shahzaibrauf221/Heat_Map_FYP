#!/usr/bin/env python3
"""
Prediction & Heatmap Generation Module
=======================================
Uses trained ML model to predict future taxi demand and generate heatmaps.

This is the MAIN script for generating predicted demand heatmaps.

Usage Examples:
    # Generate Zone × Hour heatmap for a date range
    python predict_heatmaps.py --model models/model.pkl --start "2026-02-01" --end "2026-02-07"

    # Generate heatmap for specific zones
    python predict_heatmaps.py --model models/model.pkl --start "2026-02-01" --end "2026-02-07" --zones NR1,NR2,NR3

    # Generate Day × Hour heatmap for a specific zone
    python predict_heatmaps.py --model models/model.pkl --start "2026-02-01" --end "2026-02-28" --mode date_hour --zone NR1

    # Generate all heatmap types
    python predict_heatmaps.py --model models/model.pkl --start "2026-02-01" --end "2026-02-28" --mode all
"""

import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Import model class
from train_model import DemandPredictor

# Day names for display
DAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
DAY_ABBREV = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all time features required by the model."""
    df = df.copy()
    tb = pd.to_datetime(df["time_bin"], errors="coerce")
    
    df["hour"] = tb.dt.hour
    df["day_of_week"] = tb.dt.dayofweek
    df["month"] = tb.dt.month
    df["year"] = tb.dt.year
    df["week_of_year"] = tb.dt.isocalendar().week.astype(int)

    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_rush_hour"] = (
        (~df["is_weekend"].astype(bool)) &
        (
            ((df["hour"] >= 7) & (df["hour"] <= 9)) |
            ((df["hour"] >= 17) & (df["hour"] <= 19))
        )
    ).astype(int)

    # Cyclical encodings
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)

    return df


def get_zones_from_features(features_csv: str, top_n: int = 0) -> List[str]:
    """Get zone list from historical features file, ranked by total demand."""
    df = pd.read_csv(features_csv)
    if "zone_id" not in df.columns:
        raise ValueError("features.csv must have zone_id column")

    if "pickup_count" in df.columns:
        totals = df.groupby("zone_id")["pickup_count"].sum().sort_values(ascending=False)
    else:
        totals = df["zone_id"].value_counts()

    zones = totals.index.astype(str).tolist()
    if top_n and top_n > 0:
        zones = zones[:top_n]
    return zones


def get_zones_from_model(predictor: DemandPredictor) -> List[str]:
    """Get zones from trained model."""
    zones = predictor.get_zones()
    if zones:
        return [str(z) for z in zones]
    return []


def build_prediction_grid(
    zones: List[str],
    start_dt: str,
    end_dt: str,
    bin_minutes: int = 60
) -> pd.DataFrame:
    """Create all (zone_id, time_bin) combinations for prediction."""
    start = pd.to_datetime(start_dt)
    end = pd.to_datetime(end_dt)

    if end < start:
        raise ValueError("End datetime must be >= start datetime")

    # Generate time bins
    time_bins = pd.date_range(start=start, end=end, freq=f"{bin_minutes}min")
    if len(time_bins) == 0:
        raise ValueError("No time bins created. Check your dates.")

    # Create grid: every zone × every time bin
    grid = pd.DataFrame(
        [(z, t) for z in zones for t in time_bins],
        columns=["zone_id", "time_bin"]
    )
    
    print(f"Created prediction grid: {len(zones)} zones × {len(time_bins)} time bins = {len(grid):,} rows")
    return grid


def generate_predictions(
    predictor: DemandPredictor,
    grid: pd.DataFrame
) -> pd.DataFrame:
    """Generate predictions using the trained model."""
    # Add time features
    grid = add_time_features(grid)
    
    # Predict
    predictions = predictor.predict(grid)
    grid["predicted_demand"] = predictions
    
    print(f"Predictions generated: min={predictions.min():.2f}, max={predictions.max():.2f}, mean={predictions.mean():.2f}")
    return grid


# =============================================================================
# HEATMAP PLOTTING FUNCTIONS
# =============================================================================

def plot_zone_vs_hour(
    pred_df: pd.DataFrame,
    out_path: str,
    title: str = "Predicted Demand Heatmap",
    top_zones: int = 15
):
    """
    Heatmap: Zone × Hour (aggregated across all dates).
    Shows which zones are busiest at which hours.
    """
    if pred_df.empty:
        raise ValueError("No prediction data to plot.")

    pivot = pred_df.pivot_table(
        values="predicted_demand",
        index="zone_id",
        columns="hour",
        aggfunc="mean",
        fill_value=0
    ).reindex(columns=range(24), fill_value=0)

    # Sort zones by total predicted demand
    zone_totals = pivot.sum(axis=1).sort_values(ascending=False)
    if top_zones and top_zones > 0:
        zone_totals = zone_totals.head(top_zones)
    pivot = pivot.reindex(zone_totals.index)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, max(8, len(pivot) * 0.4)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Predicted Demand (avg)")

    ax.set_title(f"{title} — Zone × Hour", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hour of Day", fontsize=12)
    ax.set_ylabel("Zone (Postcode)", fontsize=12)

    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist())

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {out_path}")


def plot_date_vs_hour(
    pred_df: pd.DataFrame,
    zone: str,
    out_path: str,
    title: str = "Predicted Demand"
):
    """
    Heatmap: Date × Hour for a specific zone.
    Shows how demand varies by date and hour.
    """
    df = pred_df[pred_df["zone_id"].astype(str) == str(zone)].copy()
    if df.empty:
        raise ValueError(f"No data found for zone: {zone}")

    df["date"] = pd.to_datetime(df["time_bin"]).dt.date

    pivot = df.pivot_table(
        values="predicted_demand",
        index="date",
        columns="hour",
        aggfunc="mean",
        fill_value=0
    ).reindex(columns=range(24), fill_value=0)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, max(6, len(pivot) * 0.3)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Predicted Demand")

    ax.set_title(f"{title} — Zone {zone}: Date × Hour", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hour of Day", fontsize=12)
    ax.set_ylabel("Date", fontsize=12)

    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(d) for d in pivot.index])

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {out_path}")


def plot_day_of_week_vs_hour(
    pred_df: pd.DataFrame,
    out_path: str,
    zone: Optional[str] = None,
    title: str = "Predicted Demand"
):
    """
    Heatmap: Day of Week × Hour.
    Shows weekly patterns.
    """
    df = pred_df.copy()
    if zone:
        df = df[df["zone_id"].astype(str) == str(zone)]
        if df.empty:
            raise ValueError(f"No data found for zone: {zone}")
        title_suffix = f" — Zone {zone}"
    else:
        title_suffix = " — All Zones"

    pivot = df.pivot_table(
        values="predicted_demand",
        index="day_of_week",
        columns="hour",
        aggfunc="mean",
        fill_value=0
    ).reindex(index=range(7), columns=range(24), fill_value=0)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 6))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Predicted Demand (avg)")

    ax.set_title(f"{title} — Day × Hour{title_suffix}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hour of Day", fontsize=12)
    ax.set_ylabel("Day of Week", fontsize=12)

    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax.set_yticks(range(7))
    ax.set_yticklabels(DAY_ABBREV)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {out_path}")


def plot_month_vs_hour(
    pred_df: pd.DataFrame,
    out_path: str,
    zone: Optional[str] = None,
    title: str = "Predicted Demand"
):
    """
    Heatmap: Month × Hour.
    Shows seasonal patterns.
    """
    df = pred_df.copy()
    if zone:
        df = df[df["zone_id"].astype(str) == str(zone)]
        if df.empty:
            raise ValueError(f"No data found for zone: {zone}")
        title_suffix = f" — Zone {zone}"
    else:
        title_suffix = " — All Zones"

    pivot = df.pivot_table(
        values="predicted_demand",
        index="month",
        columns="hour",
        aggfunc="mean",
        fill_value=0
    ).reindex(columns=range(24), fill_value=0)

    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 8))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Predicted Demand (avg)")

    ax.set_title(f"{title} — Month × Hour{title_suffix}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hour of Day", fontsize=12)
    ax.set_ylabel("Month", fontsize=12)

    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([month_names[m-1] for m in pivot.index])

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {out_path}")


def plot_zone_vs_day_of_week(
    pred_df: pd.DataFrame,
    out_path: str,
    top_zones: int = 15,
    title: str = "Predicted Demand"
):
    """
    Heatmap: Zone × Day of Week.
    Shows which zones are busiest on which days.
    """
    pivot = pred_df.pivot_table(
        values="predicted_demand",
        index="zone_id",
        columns="day_of_week",
        aggfunc="mean",
        fill_value=0
    ).reindex(columns=range(7), fill_value=0)

    # Sort by total demand
    zone_totals = pivot.sum(axis=1).sort_values(ascending=False)
    if top_zones > 0:
        zone_totals = zone_totals.head(top_zones)
    pivot = pivot.reindex(zone_totals.index)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, max(8, len(pivot) * 0.4)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Predicted Demand (avg)")

    ax.set_title(f"{title} — Zone × Day of Week", fontsize=14, fontweight="bold")
    ax.set_xlabel("Day of Week", fontsize=12)
    ax.set_ylabel("Zone", fontsize=12)

    ax.set_xticks(range(7))
    ax.set_xticklabels(DAY_ABBREV)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist())

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {out_path}")


def generate_all_heatmaps(
    pred_df: pd.DataFrame,
    output_dir: str,
    zones: List[str],
    top_zones: int = 15
):
    """Generate all types of heatmaps."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("GENERATING ALL HEATMAPS")
    print("=" * 60)

    # 1. Zone × Hour (main overview)
    plot_zone_vs_hour(
        pred_df, 
        str(out_dir / "zone_vs_hour.png"),
        top_zones=top_zones
    )

    # 2. Day of Week × Hour (all zones)
    plot_day_of_week_vs_hour(
        pred_df,
        str(out_dir / "day_vs_hour_all_zones.png")
    )

    # 3. Zone × Day of Week
    plot_zone_vs_day_of_week(
        pred_df,
        str(out_dir / "zone_vs_day.png"),
        top_zones=top_zones
    )

    # 4. Month × Hour (if multiple months in data)
    months = pred_df["month"].nunique()
    if months > 1:
        plot_month_vs_hour(
            pred_df,
            str(out_dir / "month_vs_hour.png")
        )

    # 5. Per-zone heatmaps (Date × Hour and Day × Hour)
    zone_dir = out_dir / "per_zone"
    zone_dir.mkdir(exist_ok=True)

    # Use top N zones for per-zone heatmaps
    zone_totals = pred_df.groupby("zone_id")["predicted_demand"].sum().sort_values(ascending=False)
    top_zone_list = zone_totals.head(top_zones).index.tolist()

    for zone in top_zone_list:
        zone_str = str(zone)
        
        # Date × Hour
        try:
            plot_date_vs_hour(
                pred_df,
                zone_str,
                str(zone_dir / f"{zone_str}_date_vs_hour.png")
            )
        except Exception as e:
            print(f"Warning: Could not create date×hour heatmap for {zone_str}: {e}")

        # Day of Week × Hour
        try:
            plot_day_of_week_vs_hour(
                pred_df,
                str(zone_dir / f"{zone_str}_day_vs_hour.png"),
                zone=zone_str
            )
        except Exception as e:
            print(f"Warning: Could not create day×hour heatmap for {zone_str}: {e}")

    print("=" * 60)
    print(f"All heatmaps saved to: {out_dir}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Generate predicted demand heatmaps using ML model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic: Zone × Hour heatmap for February 2026
    python predict_heatmaps.py --model models/model.pkl --start "2026-02-01" --end "2026-02-28"

    # Specific zones only
    python predict_heatmaps.py --model models/model.pkl --start "2026-02-01" --end "2026-02-28" --zones NR1,NR2,NR3

    # Date × Hour heatmap for one zone
    python predict_heatmaps.py --model models/model.pkl --start "2026-02-01" --end "2026-02-28" --mode date_hour --zone NR1

    # Generate ALL heatmap types
    python predict_heatmaps.py --model models/model.pkl --start "2026-02-01" --end "2026-02-28" --mode all --top-zones 10

    # Day × Hour weekly pattern
    python predict_heatmaps.py --model models/model.pkl --start "2026-02-01" --end "2026-02-28" --mode day_hour
        """
    )

    parser.add_argument("--model", "-m", required=True, 
                        help="Path to trained model .pkl file")
    parser.add_argument("--features", "-f", default="data/features.csv",
                        help="Historical features.csv (for zone list). Default: data/features.csv")
    
    # Date range (REQUIRED)
    parser.add_argument("--start", "-s", required=True,
                        help='Start date/time, e.g., "2026-02-01" or "2026-02-01 08:00"')
    parser.add_argument("--end", "-e", required=True,
                        help='End date/time, e.g., "2026-02-28" or "2026-02-28 23:00"')
    parser.add_argument("--bin-minutes", type=int, default=60,
                        help="Time bin size in minutes (default: 60)")

    # Zone selection
    parser.add_argument("--zones", default="",
                        help='Comma-separated zones, e.g., "NR1,NR2,NR3". If empty, uses top zones from features.csv')
    parser.add_argument("--top-zones", type=int, default=15,
                        help="Number of top zones to use (default: 15). Set to 0 for all zones.")

    # Heatmap mode
    parser.add_argument("--mode", choices=["zone_hour", "date_hour", "day_hour", "month_hour", "zone_day", "all"],
                        default="zone_hour",
                        help="Heatmap type: zone_hour, date_hour, day_hour, month_hour, zone_day, or all")
    parser.add_argument("--zone", default="",
                        help="Specific zone for date_hour/day_hour mode (e.g., NR1)")

    # Output
    parser.add_argument("--output-dir", "-o", default="heatmaps",
                        help="Output directory for heatmaps (default: heatmaps)")
    parser.add_argument("--save-csv", default="data/predictions.csv",
                        help="Save predictions to CSV (default: data/predictions.csv)")

    args = parser.parse_args()

    # =========================================================================
    # LOAD MODEL
    # =========================================================================
    print("\n" + "=" * 60)
    print("LOADING MODEL")
    print("=" * 60)
    
    predictor = DemandPredictor.load(args.model)
    model_zones = get_zones_from_model(predictor)
    print(f"Model loaded. Trained on {len(model_zones)} zones.")

    # =========================================================================
    # DETERMINE ZONES
    # =========================================================================
    if args.zones.strip():
        # User specified zones
        zones = [z.strip() for z in args.zones.split(",") if z.strip()]
        print(f"Using user-specified zones: {zones}")
    elif Path(args.features).exists():
        # Get from features file
        zones = get_zones_from_features(args.features, top_n=args.top_zones)
        print(f"Using top {len(zones)} zones from {args.features}")
    elif model_zones:
        # Use model's zones
        zones = model_zones[:args.top_zones] if args.top_zones > 0 else model_zones
        print(f"Using zones from model: {zones}")
    else:
        raise ValueError("No zones available. Provide --zones or ensure features.csv exists.")

    # =========================================================================
    # BUILD PREDICTION GRID
    # =========================================================================
    print("\n" + "=" * 60)
    print("BUILDING PREDICTION GRID")
    print("=" * 60)
    
    grid = build_prediction_grid(zones, args.start, args.end, args.bin_minutes)

    # =========================================================================
    # GENERATE PREDICTIONS
    # =========================================================================
    print("\n" + "=" * 60)
    print("GENERATING PREDICTIONS")
    print("=" * 60)
    
    pred_df = generate_predictions(predictor, grid)

    # Save predictions to CSV
    csv_path = Path(args.save_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(csv_path, index=False)
    print(f"✅ Predictions saved to: {csv_path}")

    # =========================================================================
    # GENERATE HEATMAPS
    # =========================================================================
    print("\n" + "=" * 60)
    print("GENERATING HEATMAPS")
    print("=" * 60)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "all":
        generate_all_heatmaps(pred_df, str(out_dir), zones, args.top_zones)

    elif args.mode == "zone_hour":
        plot_zone_vs_hour(
            pred_df,
            str(out_dir / "zone_vs_hour.png"),
            top_zones=args.top_zones
        )

    elif args.mode == "date_hour":
        if not args.zone:
            raise ValueError("--zone is required for date_hour mode")
        plot_date_vs_hour(
            pred_df,
            args.zone,
            str(out_dir / f"{args.zone}_date_vs_hour.png")
        )

    elif args.mode == "day_hour":
        plot_day_of_week_vs_hour(
            pred_df,
            str(out_dir / "day_vs_hour.png"),
            zone=args.zone if args.zone else None
        )

    elif args.mode == "month_hour":
        plot_month_vs_hour(
            pred_df,
            str(out_dir / "month_vs_hour.png"),
            zone=args.zone if args.zone else None
        )

    elif args.mode == "zone_day":
        plot_zone_vs_day_of_week(
            pred_df,
            str(out_dir / "zone_vs_day.png"),
            top_zones=args.top_zones
        )

    print("\n" + "=" * 60)
    print("COMPLETE!")
    print("=" * 60)
    print(f"Predictions: {csv_path}")
    print(f"Heatmaps: {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
