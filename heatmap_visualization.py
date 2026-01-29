#!/usr/bin/env python3
"""
Heatmap Visualization Module for Pickup Demand System
======================================================
Generates various heatmap visualizations from actual and predicted data.

Supported heatmap types:
1. Temporal: Hour × Day of Week (demand patterns)
2. Zone-based: Zone × Hour (spatial patterns)
3. Monthly: Month × Hour (seasonal patterns)
4. Comparison: Actual vs Predicted side-by-side

Usage:
    # Generate temporal heatmap from data
    python heatmap_visualization.py --input features.csv --type temporal --output heatmap.png

    # Generate zone heatmap
    python heatmap_visualization.py --input features.csv --type zone --output zone_heatmap.png

    # Generate all heatmaps
    python heatmap_visualization.py --input features.csv --type all --output-dir heatmaps/
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, List, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.figure import Figure

# Try to import seaborn for better styling
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

# Try to import plotly for interactive charts
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HeatmapGenerator:
    """
    Generate various heatmap visualizations for pickup demand data.
    
    Supports both matplotlib (static) and plotly (interactive) backends.
    """
    
    # Day names for proper ordering
    DAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 
                 'Friday', 'Saturday', 'Sunday']
    
    # Color palettes
    COLORMAP_DEMAND = 'YlOrRd'  # Yellow-Orange-Red for demand intensity
    COLORMAP_ZONE = 'viridis'   # For zone comparison
    COLORMAP_DIVERGING = 'RdYlGn_r'  # For error visualization
    
    def __init__(
        self,
        df: pd.DataFrame,
        value_col: str = 'pickup_count',
        predicted_col: Optional[str] = 'predicted_demand'
    ):
        """
        Initialize heatmap generator.
        
        Args:
            df: DataFrame with aggregated demand data
            value_col: Column name for actual values
            predicted_col: Column name for predicted values (if available)
        """
        self.df = df.copy()
        self.value_col = value_col
        self.predicted_col = predicted_col if predicted_col in df.columns else None
        
        # Ensure proper data types
        if 'time_bin' in self.df.columns:
            self.df['time_bin'] = pd.to_datetime(self.df['time_bin'])
            if 'hour' not in self.df.columns:
                self.df['hour'] = self.df['time_bin'].dt.hour
            if 'day_of_week' not in self.df.columns:
                self.df['day_of_week'] = self.df['time_bin'].dt.dayofweek
        
        logger.info(f"Initialized HeatmapGenerator with {len(self.df):,} records")
        logger.info(f"Value column: {value_col}, Predicted column: {self.predicted_col}")
    
    def create_temporal_heatmap(
        self,
        figsize: Tuple[int, int] = (14, 8),
        title: str = 'Pickup Demand by Hour and Day of Week',
        save_path: Optional[str] = None
    ) -> Figure:
        """
        Create Hour × Day of Week heatmap.
        
        This is the primary temporal heatmap showing demand patterns
        across hours and days.
        
        Args:
            figsize: Figure size (width, height)
            title: Plot title
            save_path: Optional path to save figure
            
        Returns:
            matplotlib Figure
        """
        # Create pivot table: rows=day_of_week, columns=hour
        pivot = self.df.pivot_table(
            values=self.value_col,
            index='day_of_week',
            columns='hour',
            aggfunc='mean',
            fill_value=0
        )
        
        # Ensure all hours and days are present
        pivot = pivot.reindex(index=range(7), columns=range(24), fill_value=0)
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        if HAS_SEABORN:
            sns.heatmap(
                pivot,
                annot=True,
                fmt='.1f',
                cmap=self.COLORMAP_DEMAND,
                linewidths=0.5,
                ax=ax,
                cbar_kws={'label': 'Avg Pickups per Hour'}
            )
        else:
            im = ax.imshow(pivot, cmap=self.COLORMAP_DEMAND, aspect='auto')
            plt.colorbar(im, ax=ax, label='Avg Pickups per Hour')
            
            # Add text annotations
            for i in range(7):
                for j in range(24):
                    val = pivot.iloc[i, j]
                    ax.text(j, i, f'{val:.1f}', ha='center', va='center',
                           color='white' if val > pivot.values.max()/2 else 'black',
                           fontsize=7)
        
        # Labels
        ax.set_xlabel('Hour of Day', fontsize=12)
        ax.set_ylabel('Day of Week', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Set tick labels
        ax.set_xticks(range(24))
        ax.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45, ha='right')
        ax.set_yticks(range(7))
        ax.set_yticklabels(self.DAY_NAMES)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved temporal heatmap to {save_path}")
        
        return fig
    
    def create_zone_heatmap(
        self,
        zone_col: str = 'zone_id',
        figsize: Tuple[int, int] = (16, 10),
        title: str = 'Pickup Demand by Zone and Hour',
        save_path: Optional[str] = None
    ) -> Figure:
        """
        Create Zone × Hour heatmap for spatial analysis.
        
        Args:
            zone_col: Column name for zone ID
            figsize: Figure size
            title: Plot title
            save_path: Optional save path
            
        Returns:
            matplotlib Figure
        """
        if zone_col not in self.df.columns:
            raise ValueError(f"Zone column '{zone_col}' not found in data")
        
        # Create pivot table: rows=zone, columns=hour
        pivot = self.df.pivot_table(
            values=self.value_col,
            index=zone_col,
            columns='hour',
            aggfunc='mean',
            fill_value=0
        )
        
        # Ensure all hours present
        pivot = pivot.reindex(columns=range(24), fill_value=0)
        
        # Sort zones by total demand
        zone_totals = pivot.sum(axis=1).sort_values(ascending=False)
        pivot = pivot.reindex(zone_totals.index)
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        if HAS_SEABORN:
            sns.heatmap(
                pivot,
                annot=True,
                fmt='.1f',
                cmap=self.COLORMAP_ZONE,
                linewidths=0.5,
                ax=ax,
                cbar_kws={'label': 'Avg Pickups per Hour'}
            )
        else:
            im = ax.imshow(pivot, cmap=self.COLORMAP_ZONE, aspect='auto')
            plt.colorbar(im, ax=ax, label='Avg Pickups per Hour')
        
        ax.set_xlabel('Hour of Day', fontsize=12)
        ax.set_ylabel('Zone ID', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        ax.set_xticks(range(24))
        ax.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved zone heatmap to {save_path}")
        
        return fig
    
    def create_monthly_heatmap(
        self,
        figsize: Tuple[int, int] = (14, 10),
        title: str = 'Pickup Demand by Month and Hour',
        save_path: Optional[str] = None
    ) -> Figure:
        """
        Create Month × Hour heatmap for seasonal patterns.
        
        Args:
            figsize: Figure size
            title: Plot title
            save_path: Optional save path
            
        Returns:
            matplotlib Figure
        """
        if 'month' not in self.df.columns:
            raise ValueError("Month column not found in data")
        
        # Create pivot table
        pivot = self.df.pivot_table(
            values=self.value_col,
            index='month',
            columns='hour',
            aggfunc='mean',
            fill_value=0
        )
        
        pivot = pivot.reindex(index=range(1, 13), columns=range(24), fill_value=0)
        
        # Month names
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if HAS_SEABORN:
            sns.heatmap(
                pivot,
                annot=True,
                fmt='.1f',
                cmap=self.COLORMAP_DEMAND,
                linewidths=0.5,
                ax=ax,
                cbar_kws={'label': 'Avg Pickups per Hour'}
            )
        else:
            im = ax.imshow(pivot, cmap=self.COLORMAP_DEMAND, aspect='auto')
            plt.colorbar(im, ax=ax, label='Avg Pickups per Hour')
        
        ax.set_xlabel('Hour of Day', fontsize=12)
        ax.set_ylabel('Month', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        ax.set_xticks(range(24))
        ax.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45, ha='right')
        ax.set_yticks(range(12))
        ax.set_yticklabels(month_names)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved monthly heatmap to {save_path}")
        
        return fig
    
    def create_comparison_heatmap(
        self,
        figsize: Tuple[int, int] = (18, 7),
        title: str = 'Actual vs Predicted Demand',
        save_path: Optional[str] = None
    ) -> Figure:
        """
        Create side-by-side heatmaps comparing actual and predicted demand.
        
        Args:
            figsize: Figure size
            title: Plot title
            save_path: Optional save path
            
        Returns:
            matplotlib Figure
        """
        if self.predicted_col is None:
            raise ValueError("No predicted column available for comparison")
        
        # Create pivot tables for actual and predicted
        pivot_actual = self.df.pivot_table(
            values=self.value_col,
            index='day_of_week',
            columns='hour',
            aggfunc='mean',
            fill_value=0
        ).reindex(index=range(7), columns=range(24), fill_value=0)
        
        pivot_predicted = self.df.pivot_table(
            values=self.predicted_col,
            index='day_of_week',
            columns='hour',
            aggfunc='mean',
            fill_value=0
        ).reindex(index=range(7), columns=range(24), fill_value=0)
        
        # Calculate difference (error)
        pivot_diff = pivot_predicted - pivot_actual
        
        # Create figure with 3 subplots
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Common colorbar range for actual and predicted
        vmin = min(pivot_actual.values.min(), pivot_predicted.values.min())
        vmax = max(pivot_actual.values.max(), pivot_predicted.values.max())
        
        # Actual heatmap
        if HAS_SEABORN:
            sns.heatmap(pivot_actual, ax=axes[0], cmap=self.COLORMAP_DEMAND,
                       vmin=vmin, vmax=vmax, annot=True, fmt='.1f',
                       cbar_kws={'label': 'Pickups'})
        else:
            im0 = axes[0].imshow(pivot_actual, cmap=self.COLORMAP_DEMAND,
                                 vmin=vmin, vmax=vmax, aspect='auto')
            plt.colorbar(im0, ax=axes[0])
        axes[0].set_title('Actual Demand', fontsize=12, fontweight='bold')
        axes[0].set_yticks(range(7))
        axes[0].set_yticklabels(self.DAY_NAMES)
        
        # Predicted heatmap
        if HAS_SEABORN:
            sns.heatmap(pivot_predicted, ax=axes[1], cmap=self.COLORMAP_DEMAND,
                       vmin=vmin, vmax=vmax, annot=True, fmt='.1f',
                       cbar_kws={'label': 'Pickups'})
        else:
            im1 = axes[1].imshow(pivot_predicted, cmap=self.COLORMAP_DEMAND,
                                 vmin=vmin, vmax=vmax, aspect='auto')
            plt.colorbar(im1, ax=axes[1])
        axes[1].set_title('Predicted Demand', fontsize=12, fontweight='bold')
        axes[1].set_yticks(range(7))
        axes[1].set_yticklabels(self.DAY_NAMES)
        
        # Difference heatmap (centered at 0)
        diff_max = max(abs(pivot_diff.values.min()), abs(pivot_diff.values.max()))
        if HAS_SEABORN:
            sns.heatmap(pivot_diff, ax=axes[2], cmap=self.COLORMAP_DIVERGING,
                       center=0, vmin=-diff_max, vmax=diff_max,
                       annot=True, fmt='.1f', cbar_kws={'label': 'Error'})
        else:
            im2 = axes[2].imshow(pivot_diff, cmap=self.COLORMAP_DIVERGING,
                                 vmin=-diff_max, vmax=diff_max, aspect='auto')
            plt.colorbar(im2, ax=axes[2])
        axes[2].set_title('Prediction Error (Pred - Actual)', fontsize=12, fontweight='bold')
        axes[2].set_yticks(range(7))
        axes[2].set_yticklabels(self.DAY_NAMES)
        
        # X labels for all
        for ax in axes:
            ax.set_xticks(range(24))
            ax.set_xticklabels([f'{h:02d}' for h in range(24)], rotation=45)
            ax.set_xlabel('Hour')
        
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved comparison heatmap to {save_path}")
        
        return fig
    
    def create_interactive_temporal_heatmap(
        self,
        title: str = 'Interactive Pickup Demand Heatmap',
        save_path: Optional[str] = None
    ):
        """
        Create interactive temporal heatmap using Plotly.
        
        Args:
            title: Plot title
            save_path: Optional path to save HTML
            
        Returns:
            Plotly Figure
        """
        if not HAS_PLOTLY:
            logger.warning("Plotly not installed. Install with: pip install plotly")
            return None
        
        pivot = self.df.pivot_table(
            values=self.value_col,
            index='day_of_week',
            columns='hour',
            aggfunc='mean',
            fill_value=0
        ).reindex(index=range(7), columns=range(24), fill_value=0)
        
        fig = go.Figure(data=go.Heatmap(
            z=pivot.values,
            x=[f'{h:02d}:00' for h in range(24)],
            y=self.DAY_NAMES,
            colorscale='YlOrRd',
            colorbar=dict(title='Avg Pickups'),
            hovertemplate='%{y}, %{x}<br>Pickups: %{z:.1f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=dict(text=title, font=dict(size=16)),
            xaxis_title='Hour of Day',
            yaxis_title='Day of Week',
            width=900,
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved interactive heatmap to {save_path}")
        
        return fig
    
    def generate_all_heatmaps(
        self,
        output_dir: str = 'heatmaps',
        interactive: bool = True
    ) -> dict:
        """
        Generate all available heatmap types and save them.
        
        Args:
            output_dir: Directory to save heatmaps
            interactive: Whether to generate interactive (Plotly) versions
            
        Returns:
            Dictionary of generated file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        generated = {}
        
        # 1. Temporal heatmap
        try:
            self.create_temporal_heatmap(
                save_path=output_dir / 'temporal_heatmap.png'
            )
            generated['temporal'] = str(output_dir / 'temporal_heatmap.png')
            plt.close()
        except Exception as e:
            logger.error(f"Failed to create temporal heatmap: {e}")
        
        # 2. Zone heatmap (if zone data available)
        if 'zone_id' in self.df.columns:
            try:
                self.create_zone_heatmap(
                    save_path=output_dir / 'zone_heatmap.png'
                )
                generated['zone'] = str(output_dir / 'zone_heatmap.png')
                plt.close()
            except Exception as e:
                logger.error(f"Failed to create zone heatmap: {e}")
        
        # 3. Monthly heatmap
        if 'month' in self.df.columns:
            try:
                self.create_monthly_heatmap(
                    save_path=output_dir / 'monthly_heatmap.png'
                )
                generated['monthly'] = str(output_dir / 'monthly_heatmap.png')
                plt.close()
            except Exception as e:
                logger.error(f"Failed to create monthly heatmap: {e}")
        
        # 4. Comparison heatmap (if predictions available)
        if self.predicted_col:
            try:
                self.create_comparison_heatmap(
                    save_path=output_dir / 'comparison_heatmap.png'
                )
                generated['comparison'] = str(output_dir / 'comparison_heatmap.png')
                plt.close()
            except Exception as e:
                logger.error(f"Failed to create comparison heatmap: {e}")
        
        # 5. Interactive heatmap (if Plotly available)
        if interactive and HAS_PLOTLY:
            try:
                self.create_interactive_temporal_heatmap(
                    save_path=output_dir / 'interactive_heatmap.html'
                )
                generated['interactive'] = str(output_dir / 'interactive_heatmap.html')
            except Exception as e:
                logger.error(f"Failed to create interactive heatmap: {e}")
        
        logger.info(f"Generated {len(generated)} heatmaps in {output_dir}")
        return generated


def main():
    """CLI entry point for heatmap generation."""
    parser = argparse.ArgumentParser(
        description='Generate heatmap visualizations for pickup demand',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate temporal heatmap
    python heatmap_visualization.py --input features.csv --type temporal --output heatmap.png

    # Generate zone heatmap
    python heatmap_visualization.py --input features.csv --type zone --output zone_heatmap.png

    # Generate all heatmaps
    python heatmap_visualization.py --input features.csv --type all --output-dir heatmaps/

    # Compare actual vs predicted
    python heatmap_visualization.py --input predictions.csv --type comparison --output comparison.png
        """
    )
    
    parser.add_argument('--input', '-i', required=True,
                        help='Input CSV with aggregated data')
    parser.add_argument('--type', '-t',
                        choices=['temporal', 'zone', 'monthly', 'comparison', 
                                 'interactive', 'all'],
                        default='temporal',
                        help='Type of heatmap to generate')
    parser.add_argument('--output', '-o',
                        help='Output file path (for single heatmap)')
    parser.add_argument('--output-dir',
                        help='Output directory (for --type all)')
    parser.add_argument('--value-col', default='pickup_count',
                        help='Column name for values (default: pickup_count)')
    parser.add_argument('--predicted-col', default='predicted_demand',
                        help='Column name for predictions (default: predicted_demand)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Load data
        logger.info(f"Loading data from {args.input}")
        df = pd.read_csv(args.input)
        
        # Parse time_bin if present
        if 'time_bin' in df.columns:
            df['time_bin'] = pd.to_datetime(df['time_bin'])
        
        logger.info(f"Loaded {len(df):,} records")
        
        # Initialize generator
        generator = HeatmapGenerator(
            df,
            value_col=args.value_col,
            predicted_col=args.predicted_col
        )
        
        # Generate heatmaps based on type
        if args.type == 'all':
            output_dir = args.output_dir or 'heatmaps'
            generated = generator.generate_all_heatmaps(output_dir)
            
            print("\n" + "="*50)
            print("GENERATED HEATMAPS")
            print("="*50)
            for name, path in generated.items():
                print(f"  {name}: {path}")
            print("="*50)
        
        else:
            output_path = args.output or f'{args.type}_heatmap.png'
            
            if args.type == 'temporal':
                generator.create_temporal_heatmap(save_path=output_path)
            elif args.type == 'zone':
                generator.create_zone_heatmap(save_path=output_path)
            elif args.type == 'monthly':
                generator.create_monthly_heatmap(save_path=output_path)
            elif args.type == 'comparison':
                generator.create_comparison_heatmap(save_path=output_path)
            elif args.type == 'interactive':
                output_path = args.output or 'interactive_heatmap.html'
                generator.create_interactive_temporal_heatmap(save_path=output_path)
            
            print(f"\n✅ Heatmap saved to: {output_path}")
        
        plt.close('all')
        
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == '__main__':
    main()
