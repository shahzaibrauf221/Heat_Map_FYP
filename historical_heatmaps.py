#!/usr/bin/env python3
"""
Historical Heatmap Visualization
================================
Generates heatmaps from actual historical booking data (features.csv).

Usage:
    python historical_heatmaps.py --input data/features.csv --zone NR1 --output-dir heatmaps/historical
    python historical_heatmaps.py --input data/features.csv --mode all --output-dir heatmaps/historical
"""

import argparse
from pathlib import Path
from typing import Optional, List

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DAY_ABBREV = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']


def plot_zone_vs_hour_historical(
    df: pd.DataFrame,
    out_path: str,
    top_zones: int = 15
):
    """Historical heatmap: Zone × Hour."""
    pivot = df.pivot_table(
        values="pickup_count",
        index="zone_id",
        columns="hour",
        aggfunc="mean",
        fill_value=0
    ).reindex(columns=range(24), fill_value=0)

    zone_totals = pivot.sum(axis=1).sort_values(ascending=False)
    if top_zones > 0:
        zone_totals = zone_totals.head(top_zones)
    pivot = pivot.reindex(zone_totals.index)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, max(8, len(pivot) * 0.4)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Actual Pickups (avg)")

    ax.set_title("Historical Demand — Zone × Hour", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Zone")

    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist())

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {out_path}")


def plot_day_vs_hour_historical(
    df: pd.DataFrame,
    out_path: str,
    zone: Optional[str] = None
):
    """Historical heatmap: Day of Week × Hour."""
    data = df.copy()
    if zone:
        data = data[data["zone_id"].astype(str) == str(zone)]
        title = f"Historical Demand — Zone {zone}: Day × Hour"
    else:
        title = "Historical Demand — Day × Hour (All Zones)"

    if data.empty:
        print(f"Warning: No data for zone {zone}")
        return

    pivot = data.pivot_table(
        values="pickup_count",
        index="day_of_week",
        columns="hour",
        aggfunc="mean",
        fill_value=0
    ).reindex(index=range(7), columns=range(24), fill_value=0)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 6))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Actual Pickups (avg)")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Day of Week")

    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax.set_yticks(range(7))
    ax.set_yticklabels(DAY_ABBREV)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {out_path}")


def plot_zone_month_day_hour(
    df: pd.DataFrame,
    zone: str,
    out_dir: str
):
    """Generate per-month Day × Hour heatmaps for a zone."""
    data = df[df["zone_id"].astype(str) == str(zone)].copy()
    if data.empty:
        print(f"Warning: No data for zone {zone}")
        return

    data["time_bin"] = pd.to_datetime(data["time_bin"])
    data["month"] = data["time_bin"].dt.month
    data["day"] = data["time_bin"].dt.day
    data["hour"] = data["time_bin"].dt.hour

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for month in sorted(data["month"].unique()):
        mdf = data[data["month"] == month]

        pivot = mdf.pivot_table(
            values="pickup_count",
            index="day",
            columns="hour",
            aggfunc="sum",
            fill_value=0
        ).reindex(index=range(1, 32), columns=range(24), fill_value=0)

        fig, ax = plt.subplots(figsize=(16, 8))
        im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
        plt.colorbar(im, ax=ax, label="Total Pickups")

        ax.set_title(f"Zone {zone} — Month {month} (Day × Hour)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Day of Month")

        ax.set_xticks(range(24))
        ax.set_xticklabels([f"{h:02d}" for h in range(24)])

        plt.tight_layout()
        save_path = out_path / f"{zone}_month_{month:02d}_day_vs_hour.png"
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate historical demand heatmaps")
    parser.add_argument("--input", "-i", default="data/features.csv",
                        help="Input features CSV")
    parser.add_argument("--output-dir", "-o", default="heatmaps/historical",
                        help="Output directory")
    parser.add_argument("--zone", default="",
                        help="Specific zone for per-zone heatmaps")
    parser.add_argument("--mode", choices=["zone_hour", "day_hour", "monthly", "all"],
                        default="zone_hour",
                        help="Heatmap type")
    parser.add_argument("--top-zones", type=int, default=15,
                        help="Number of top zones (default: 15)")

    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df["time_bin"] = pd.to_datetime(df["time_bin"], errors="coerce")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "zone_hour" or args.mode == "all":
        plot_zone_vs_hour_historical(df, str(out_dir / "zone_vs_hour.png"), args.top_zones)

    if args.mode == "day_hour" or args.mode == "all":
        plot_day_vs_hour_historical(df, str(out_dir / "day_vs_hour_all.png"))

    if args.mode == "monthly" or args.mode == "all":
        if args.zone:
            plot_zone_month_day_hour(df, args.zone, str(out_dir / "monthly"))
        elif args.mode == "all":
            # Do monthly for top zones
            zone_totals = df.groupby("zone_id")["pickup_count"].sum().sort_values(ascending=False)
            top_zones = zone_totals.head(5).index.tolist()
            for zone in top_zones:
                plot_zone_month_day_hour(df, str(zone), str(out_dir / "monthly"))

    print(f"\n✅ Historical heatmaps saved to: {out_dir}")


if __name__ == "__main__":
    main()
