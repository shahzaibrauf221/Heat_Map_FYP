#!/usr/bin/env python3
"""
ICABBI HeatMap Display - Streamlit Interface
=============================================
Beautiful web interface for taxi demand prediction heatmaps.

Usage:
    streamlit run streamlit_heatmap_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from pathlib import Path
import pickle
import io

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="ICABBI HeatMap Display",
    page_icon="🚖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# ALL 65 ZONES WITH FULL LOCATION NAMES
# ============================================================================
ZONE_DATA = {
    "CB2": "Cambridge City Centre",
    "CB8": "Newmarket, Suffolk",
    "CM24": "Stansted Airport, Essex",
    "CO3": "Colchester West, Essex",
    "CO10": "Sudbury, Suffolk",
    "CR4": "Mitcham, South London",
    "EC2A": "Liverpool Street, City of London",
    "IP18": "Southwold, Suffolk Coast",
    "IP19": "Halesworth, Suffolk",
    "IP20": "Harleston, Norfolk/Suffolk Border",
    "IP21": "Eye, Suffolk",
    "IP22": "Diss, South Norfolk",
    "IP24": "Thetford, Norfolk",
    "IP25": "Watton, Norfolk",
    "IP26": "Downham Market Area",
    "IP28": "Mildenhall, Suffolk",
    "N1": "Islington, North London",
    "N44": "North London Area",
    "NR1": "Norwich City Centre",
    "NR2": "Norwich - Eaton & Golden Triangle",
    "NR3": "Norwich - Catton & Mile Cross",
    "NR4": "Norwich - Earlham & UEA University",
    "NR5": "Norwich - Costessey & Bowthorpe",
    "NR6": "Norwich - Hellesdon & Airport Industrial",
    "NR7": "Norwich - Thorpe St Andrew",
    "NR8": "Taverham & Drayton",
    "NR9": "Easton & Honingham",
    "NR10": "Horsford & Reepham",
    "NR11": "Aylsham, North Norfolk",
    "NR12": "Wroxham & Hoveton (Norfolk Broads)",
    "NR13": "Blofield & Brundall",
    "NR14": "Poringland & Loddon",
    "NR15": "Long Stratton & Wymondham South",
    "NR16": "Wymondham Town",
    "NR17": "Attleborough",
    "NR18": "Wymondham & Hethersett",
    "NR19": "Dereham, Mid Norfolk",
    "NR20": "Dereham North & Gressenhall",
    "NR21": "Fakenham, North Norfolk",
    "NR23": "Wells-next-the-Sea, North Norfolk Coast",
    "NR24": "Holt, North Norfolk",
    "NR25": "Sheringham & Cromer Area",
    "NR27": "Cromer, North Norfolk Coast",
    "NR28": "North Walsham",
    "NR29": "Great Yarmouth North & Caister",
    "NR30": "Great Yarmouth Town Centre",
    "NR31": "Great Yarmouth South & Gorleston",
    "NR32": "Lowestoft North, Suffolk",
    "NR33": "Lowestoft South, Suffolk",
    "NR34": "Beccles & Bungay, Suffolk",
    "NR35": "Harleston & Pulham Area",
    "PE6": "Peterborough North, Market Deeping",
    "PE30": "King's Lynn Town Centre",
    "PE31": "Hunstanton & Heacham",
    "PE32": "King's Lynn East & Gayton",
    "PE35": "Sandringham & Dersingham",
    "PE37": "Swaffham, Mid Norfolk",
    "PE38": "Downham Market",
    "PL45": "Plymouth Area, Devon",
    "RG12": "Bracknell, Berkshire",
    "RH6": "Gatwick Airport, Surrey",
    "SW1P": "Westminster, Central London",
    "TS19": "Stockton-on-Tees, North East",
    "TW6": "Heathrow Airport, London",
    "W11": "Notting Hill, West London",
}

ZONE_DISPLAY = {f"{code} - {name}": code for code, name in ZONE_DATA.items()}
ZONE_LIST = list(ZONE_DISPLAY.keys())
ZONE_CODES = list(ZONE_DATA.keys())

DAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
DAY_ABBREV = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

# ============================================================================
# CUSTOM CSS
# ============================================================================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    .main-header {
        background: linear-gradient(90deg, #e94560 0%, #ff6b6b 100%);
        padding: 25px 35px;
        border-radius: 20px;
        margin-bottom: 30px;
        box-shadow: 0 15px 50px rgba(233, 69, 96, 0.4);
        text-align: center;
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 3px 3px 6px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        color: rgba(255,255,255,0.95);
        margin: 12px 0 0 0;
        font-size: 1.2rem;
    }
    
    .metric-card {
        background: linear-gradient(145deg, #1e3a5f 0%, #16213e 100%);
        padding: 25px;
        border-radius: 18px;
        border: 1px solid rgba(233, 69, 96, 0.3);
        margin: 10px 0;
        box-shadow: 0 8px 30px rgba(0,0,0,0.4);
        text-align: center;
    }
    
    .metric-card h3 {
        color: #e94560;
        margin: 0 0 12px 0;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    .metric-card .value {
        color: white;
        font-size: 2.2rem;
        font-weight: 700;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #e94560 0%, #ff6b6b 100%);
        color: white;
        border: none;
        padding: 15px 35px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 1.1rem;
        box-shadow: 0 8px 25px rgba(233, 69, 96, 0.5);
        width: 100%;
    }
    
    .info-box {
        background: linear-gradient(145deg, #0f3460 0%, #16213e 100%);
        padding: 20px 25px;
        border-radius: 15px;
        border-left: 5px solid #e94560;
        margin: 20px 0;
    }
    
    .info-box p {
        color: rgba(255,255,255,0.9);
        margin: 0;
    }
    
    .zone-info {
        background: linear-gradient(145deg, #1e3a5f 0%, #0f3460 100%);
        padding: 15px 20px;
        border-radius: 12px;
        margin: 10px 0;
        border: 1px solid rgba(233, 69, 96, 0.2);
    }
    
    .zone-info h4 {
        color: #ff6b6b;
        margin: 0 0 5px 0;
    }
    
    .zone-info p {
        color: rgba(255,255,255,0.8);
        margin: 0;
        font-size: 0.9rem;
    }
    
    .prediction-info {
        background: linear-gradient(145deg, #1b4332 0%, #2d6a4f 100%);
        padding: 15px 20px;
        border-radius: 12px;
        margin: 15px 0;
        border-left: 4px solid #52b788;
    }
    
    .prediction-info p {
        color: rgba(255,255,255,0.9);
        margin: 0;
        font-size: 0.95rem;
    }
    
    .footer {
        text-align: center;
        padding: 30px;
        color: rgba(255,255,255,0.5);
        margin-top: 50px;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_time_features(df):
    df = df.copy()
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    df['year'] = df['datetime'].dt.year
    df['week_of_year'] = df['datetime'].dt.isocalendar().week.astype(int)  # ADDED - was missing!
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_rush_hour'] = (
        (~df['is_weekend'].astype(bool)) &
        (((df['hour'] >= 7) & (df['hour'] <= 9)) | ((df['hour'] >= 17) & (df['hour'] <= 19)))
    ).astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * (df['month'] - 1) / 12)
    df['month_cos'] = np.cos(2 * np.pi * (df['month'] - 1) / 12)
    return df


def generate_prediction_data(zones, start_date, end_date):
    """Generate a row for each (datetime, zone) combination for prediction."""
    date_range = pd.date_range(start=start_date, end=end_date, freq='H')
    rows = []
    for dt in date_range:
        for zone in zones:
            rows.append({'datetime': dt, 'zone_id': zone})
    df = pd.DataFrame(rows)
    df = create_time_features(df)
    return df


def load_model(model_path):
    """Load trained model from pickle file."""
    try:
        with open(model_path, 'rb') as f:
            save_data = pickle.load(f)
        
        class LoadedModel:
            def __init__(self, data):
                self.model = data['model']
                self.scaler = data['scaler']
                self.zone_encoder = data['zone_encoder']
                self.feature_columns = data['feature_columns']
                self.model_type = data['model_type']
                self.include_zone = data.get('include_zone', True)
            
            def prepare_features(self, df, fit_encoders=False):
                feature_cols = []
                df = df.copy()
                # Must match EXACT order from train_model.py
                temporal = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_rush_hour',
                           'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
                optional = ['week_of_year', 'year', 'month_sin', 'month_cos']
                
                # Add features in same order as training
                for col in temporal:
                    if col in df.columns:
                        feature_cols.append(col)
                for col in optional:
                    if col in df.columns:
                        feature_cols.append(col)
                        
                if self.include_zone and 'zone_id' in df.columns:
                    z = df['zone_id'].astype(str).fillna('UNKNOWN').str.strip()
                    known = set(self.zone_encoder.classes_)
                    df['zone_encoded'] = z.apply(
                        lambda x: int(self.zone_encoder.transform([x])[0]) if x in known else -1
                    )
                    feature_cols.append('zone_encoded')
                
                # Use the model's original feature columns order if available
                if hasattr(self, 'feature_columns') and self.feature_columns:
                    # Reorder to match training order
                    ordered_cols = [c for c in self.feature_columns if c in feature_cols or c in df.columns]
                    feature_cols = ordered_cols
                
                X = df[feature_cols].values.astype(float)
                return np.nan_to_num(X, nan=0.0)
            
            def get_zones(self):
                if self.zone_encoder:
                    return list(self.zone_encoder.classes_)
                return []
        
        return LoadedModel(save_data)
    except Exception as e:
        return None


# ============================================================================
# HEATMAP FUNCTIONS - WITH AGGREGATION CHOICE
# ============================================================================

def plot_zone_vs_hour(df, value_col='predicted_demand', agg_method='sum'):
    """
    Zone × Hour Heatmap
    - SUM: Total predicted pickups across all days in date range
    - MEAN: Average predicted pickups per day at each hour
    """
    pivot = df.pivot_table(values=value_col, index='zone_id', columns='hour',
                           aggfunc=agg_method, fill_value=0).reindex(columns=range(24), fill_value=0)
    zone_totals = pivot.sum(axis=1).sort_values(ascending=False)
    pivot = pivot.reindex(zone_totals.index)
    
    fig, ax = plt.subplots(figsize=(16, max(8, len(pivot) * 0.4)))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    
    im = ax.imshow(pivot.values, aspect='auto', cmap='YlOrRd')
    cbar = plt.colorbar(im, ax=ax)
    
    if agg_method == 'sum':
        cbar.set_label('Total Predicted Pickups', color='white')
        title = 'Zone × Hour — Total Predicted Pickups'
    else:
        cbar.set_label('Avg Predicted Pickups/Day', color='white')
        title = 'Zone × Hour — Average Pickups Per Day'
    
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    ax.set_title(title, fontsize=16, fontweight='bold', color='white', pad=20)
    ax.set_xlabel('Hour of Day', fontsize=12, color='white')
    ax.set_ylabel('Zone', fontsize=12, color='white')
    ax.set_xticks(range(24))
    ax.set_xticklabels([f'{h:02d}' for h in range(24)], color='white')
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist(), color='white')
    ax.tick_params(axis='both', colors='white')
    plt.tight_layout()
    return fig


def plot_day_vs_hour(df, zone=None, value_col='predicted_demand', agg_method='sum'):
    """
    Day of Week × Hour Heatmap
    Shows weekly pattern - which days/hours are busiest
    """
    data = df.copy()
    if zone:
        data = data[data['zone_id'].astype(str) == str(zone)]
        zone_name = ZONE_DATA.get(zone, "")
        title_zone = f'Zone {zone} ({zone_name})'
    else:
        title_zone = 'All Zones'
    
    pivot = data.pivot_table(values=value_col, index='day_of_week', columns='hour',
                             aggfunc=agg_method, fill_value=0).reindex(index=range(7), columns=range(24), fill_value=0)
    
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    
    im = ax.imshow(pivot.values, aspect='auto', cmap='YlOrRd')
    cbar = plt.colorbar(im, ax=ax)
    
    if agg_method == 'sum':
        cbar.set_label('Total Predicted Pickups', color='white')
        title = f'{title_zone} — Day × Hour (Total)'
    else:
        cbar.set_label('Avg Predicted Pickups', color='white')
        title = f'{title_zone} — Day × Hour (Average)'
    
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    ax.set_title(title, fontsize=16, fontweight='bold', color='white', pad=20)
    ax.set_xlabel('Hour of Day', fontsize=12, color='white')
    ax.set_ylabel('Day of Week', fontsize=12, color='white')
    ax.set_xticks(range(24))
    ax.set_xticklabels([f'{h:02d}' for h in range(24)], color='white')
    ax.set_yticks(range(7))
    ax.set_yticklabels(DAY_ABBREV, color='white')
    ax.tick_params(axis='both', colors='white')
    plt.tight_layout()
    return fig


def plot_date_vs_hour(df, zone, value_col='predicted_demand'):
    """
    Date × Hour Heatmap for a single zone
    Shows ACTUAL predicted counts for each date and hour - NO averaging needed
    Each cell = model's prediction for that specific (date, hour, zone)
    """
    data = df[df['zone_id'].astype(str) == str(zone)].copy()
    if data.empty:
        return None
    
    data['date'] = data['datetime'].dt.date
    
    # Each (date, hour) should have exactly 1 prediction - use sum just in case
    pivot = data.pivot_table(values=value_col, index='date', columns='hour',
                             aggfunc='sum', fill_value=0).reindex(columns=range(24), fill_value=0)
    
    fig, ax = plt.subplots(figsize=(16, max(8, len(pivot) * 0.3)))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    
    im = ax.imshow(pivot.values, aspect='auto', cmap='YlOrRd')
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Predicted Pickup Count', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    zone_name = ZONE_DATA.get(zone, "")
    ax.set_title(f'Zone {zone} ({zone_name}) — Predicted Pickups by Date & Hour', 
                 fontsize=16, fontweight='bold', color='white', pad=20)
    ax.set_xlabel('Hour of Day', fontsize=12, color='white')
    ax.set_ylabel('Date', fontsize=12, color='white')
    ax.set_xticks(range(24))
    ax.set_xticklabels([f'{h:02d}' for h in range(24)], color='white')
    
    n_dates = len(pivot.index)
    step = max(1, n_dates // 15)
    ax.set_yticks(range(0, n_dates, step))
    ax.set_yticklabels([str(pivot.index[i]) for i in range(0, n_dates, step)], color='white', fontsize=9)
    ax.tick_params(axis='both', colors='white')
    plt.tight_layout()
    return fig


def plot_zone_vs_day(df, value_col='predicted_demand', agg_method='sum'):
    """Zone × Day of Week Heatmap"""
    pivot = df.pivot_table(values=value_col, index='zone_id', columns='day_of_week',
                           aggfunc=agg_method, fill_value=0).reindex(columns=range(7), fill_value=0)
    zone_totals = pivot.sum(axis=1).sort_values(ascending=False)
    pivot = pivot.reindex(zone_totals.index)
    
    fig, ax = plt.subplots(figsize=(12, max(8, len(pivot) * 0.4)))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    
    im = ax.imshow(pivot.values, aspect='auto', cmap='YlOrRd')
    cbar = plt.colorbar(im, ax=ax)
    
    if agg_method == 'sum':
        cbar.set_label('Total Predicted Pickups', color='white')
        title = 'Zone × Day of Week (Total)'
    else:
        cbar.set_label('Avg Predicted Pickups', color='white')
        title = 'Zone × Day of Week (Average)'
    
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    ax.set_title(title, fontsize=16, fontweight='bold', color='white', pad=20)
    ax.set_xlabel('Day of Week', fontsize=12, color='white')
    ax.set_ylabel('Zone', fontsize=12, color='white')
    ax.set_xticks(range(7))
    ax.set_xticklabels(DAY_ABBREV, color='white')
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist(), color='white')
    ax.tick_params(axis='both', colors='white')
    plt.tight_layout()
    return fig


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🚖 ICABBI HeatMap Display</h1>
        <p>Taxi Demand Prediction & Visualization System</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        st.markdown("---")
        
        # Model Path
        st.markdown("### 📦 Model Settings")
        model_path = st.text_input(
            "Model Path",
            value="models/model.pkl",
            help="Path to trained model (.pkl file)"
        )
        
        st.markdown("---")
        
        # Zone Selection with Full Names
        st.markdown("### 📍 Zone Selection")
        
        zone_mode = st.radio("Selection Mode", ["Single Zone", "Multiple Zones", "All Zones"])
        
        if zone_mode == "Single Zone":
            selected_display = st.selectbox(
                "Select Zone",
                options=ZONE_LIST,
                index=ZONE_LIST.index("NR1 - Norwich City Centre") if "NR1 - Norwich City Centre" in ZONE_LIST else 0,
                help="Choose a zone - shows Zone Code and Location Name"
            )
            selected_zones = [ZONE_DISPLAY[selected_display]]
            
            zone_code = ZONE_DISPLAY[selected_display]
            st.markdown(f"""
            <div class="zone-info">
                <h4>📍 {zone_code}</h4>
                <p>{ZONE_DATA[zone_code]}</p>
            </div>
            """, unsafe_allow_html=True)
            
        elif zone_mode == "Multiple Zones":
            selected_displays = st.multiselect(
                "Select Zones",
                options=ZONE_LIST,
                default=[z for z in ZONE_LIST if z.startswith("NR1 ") or z.startswith("NR2 ") or z.startswith("NR3 ")][:5],
                help="Select multiple zones"
            )
            selected_zones = [ZONE_DISPLAY[d] for d in selected_displays]
            st.info(f"Selected: {len(selected_zones)} zones")
        else:
            selected_zones = ZONE_CODES.copy()
            st.success(f"Using all {len(selected_zones)} zones")
        
        st.markdown("---")
        
        # Date Selection
        st.markdown("### 📅 Date Range")
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", value=datetime.now().date())
        with col2:
            end_date = st.date_input("End Date", value=(datetime.now() + timedelta(days=7)).date())
        
        st.markdown("---")
        
        # Heatmap Type
        st.markdown("### 🗺️ Heatmap Type")
        heatmap_type = st.selectbox(
            "Select Visualization",
            ["Date × Hour (Single Zone) ⭐", "Zone × Hour", "Day × Hour (Weekly Pattern)", "Zone × Day of Week", "All Heatmaps"]
        )
        
        # Aggregation Method
        st.markdown("### 📊 Aggregation Method")
        agg_method = st.radio(
            "How to combine predictions?",
            ["sum", "mean"],
            format_func=lambda x: "SUM (Total Pickups)" if x == "sum" else "AVERAGE (Per Day)",
            help="SUM = Total predicted pickups for entire date range\nAVERAGE = Average predicted pickups per day"
        )
        
        st.markdown("---")
        
        # Generate Button
        generate_btn = st.button("🚀 GENERATE HEATMAP", type="primary", use_container_width=True)
    
    # Main Content
    if generate_btn:
        if not selected_zones:
            st.error("⚠️ Please select at least one zone!")
            return
        
        if start_date > end_date:
            st.error("⚠️ Start date must be before end date!")
            return
        
        # Calculate days in range
        num_days = (end_date - start_date).days + 1
        
        # Load Model
        with st.spinner("🔄 Loading model..."):
            model = load_model(model_path) if Path(model_path).exists() else None
        
        # Generate Predictions
        with st.spinner("📊 Generating predictions from model..."):
            df = generate_prediction_data(
                selected_zones,
                datetime.combine(start_date, datetime.min.time()),
                datetime.combine(end_date, datetime.max.time())
            )
            
            if model:
                try:
                    X = model.prepare_features(df, fit_encoders=False)
                    predictions = model.model.predict(X)
                    df['predicted_demand'] = np.maximum(predictions, 0)
                    model_used = True
                    model_type = model.model_type
                except Exception as e:
                    st.error(f"Model prediction error: {e}")
                    model_used = False
                    np.random.seed(42)
                    base = np.random.randint(5, 25, len(df))
                    hour_factor = 1 + 0.5 * np.sin(2 * np.pi * df['hour'].values / 24 - np.pi/2)
                    df['predicted_demand'] = (base * hour_factor).astype(int)
                    model_type = "Demo"
            else:
                st.warning("⚠️ Model not found at specified path - showing demo data")
                model_used = False
                np.random.seed(42)
                base = np.random.randint(5, 25, len(df))
                hour_factor = 1 + 0.5 * np.sin(2 * np.pi * df['hour'].values / 24 - np.pi/2)
                df['predicted_demand'] = (base * hour_factor).astype(int)
                model_type = "Demo"
        
        # Show prediction explanation
        if model_used:
            st.markdown(f"""
            <div class="prediction-info">
                <p>✅ <strong>Model Used:</strong> {model_type}</p>
                <p>📊 <strong>How it works:</strong> The model predicts pickup count for EACH (zone, date, hour) combination.</p>
                <p>📅 <strong>Date Range:</strong> {start_date} to {end_date} ({num_days} days)</p>
                <p>🔢 <strong>Total Predictions:</strong> {len(df):,} individual predictions ({len(selected_zones)} zones × {num_days} days × 24 hours)</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Metrics
        st.markdown("### 📊 Prediction Summary")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown(f"""<div class="metric-card"><h3>Predictions</h3><div class="value">{len(df):,}</div></div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""<div class="metric-card"><h3>Zones</h3><div class="value">{len(selected_zones)}</div></div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""<div class="metric-card"><h3>Days</h3><div class="value">{num_days}</div></div>""", unsafe_allow_html=True)
        with col4:
            st.markdown(f"""<div class="metric-card"><h3>Total Pickups</h3><div class="value">{df['predicted_demand'].sum():,.0f}</div></div>""", unsafe_allow_html=True)
        with col5:
            st.markdown(f"""<div class="metric-card"><h3>Avg/Hour</h3><div class="value">{df['predicted_demand'].mean():.1f}</div></div>""", unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### 🗺️ Heatmap Visualizations")
        
        # Show sample predictions table
        with st.expander("📋 View Sample Predictions (First 20 rows)", expanded=False):
            sample_df = df[['datetime', 'zone_id', 'hour', 'day_of_week', 'predicted_demand']].head(20)
            sample_df['day_name'] = sample_df['day_of_week'].map(lambda x: DAY_ABBREV[x])
            st.dataframe(sample_df[['datetime', 'zone_id', 'hour', 'day_name', 'predicted_demand']], use_container_width=True)
            st.caption("Each row = ONE prediction from the model for a specific (zone, date, hour)")
        
        # Generate Heatmaps
        if heatmap_type in ["Date × Hour (Single Zone) ⭐", "All Heatmaps"]:
            if zone_mode == "Single Zone":
                st.markdown(f"#### 📅 Date × Hour — Zone {selected_zones[0]} (Actual Predicted Counts)")
                st.caption("Each cell shows the MODEL'S PREDICTED pickup count for that specific date and hour")
                fig = plot_date_vs_hour(df, selected_zones[0])
                if fig:
                    st.pyplot(fig)
                    plt.close()
        
        if heatmap_type in ["Zone × Hour", "All Heatmaps"]:
            st.markdown(f"#### 🏢 Zone × Hour Heatmap ({'Total' if agg_method == 'sum' else 'Average'})")
            if agg_method == 'sum':
                st.caption(f"Each cell = SUM of all predicted pickups for that zone+hour across {num_days} days")
            else:
                st.caption(f"Each cell = AVERAGE predicted pickups per day for that zone+hour")
            fig = plot_zone_vs_hour(df, agg_method=agg_method)
            st.pyplot(fig)
            plt.close()
        
        if heatmap_type in ["Day × Hour (Weekly Pattern)", "All Heatmaps"]:
            st.markdown(f"#### 📆 Day × Hour Weekly Pattern ({'Total' if agg_method == 'sum' else 'Average'})")
            zone_for_day = selected_zones[0] if zone_mode == "Single Zone" else None
            fig = plot_day_vs_hour(df, zone=zone_for_day, agg_method=agg_method)
            st.pyplot(fig)
            plt.close()
        
        if heatmap_type in ["Zone × Day of Week", "All Heatmaps"]:
            st.markdown(f"#### 📊 Zone × Day of Week ({'Total' if agg_method == 'sum' else 'Average'})")
            fig = plot_zone_vs_day(df, agg_method=agg_method)
            st.pyplot(fig)
            plt.close()
        
        # Download Section
        st.markdown("---")
        st.markdown("### 💾 Download Predictions")
        
        col1, col2 = st.columns(2)
        with col1:
            csv_buffer = io.StringIO()
            export_df = df[['datetime', 'zone_id', 'hour', 'day_of_week', 'predicted_demand']].copy()
            export_df['day_name'] = export_df['day_of_week'].map(lambda x: DAY_ABBREV[x])
            export_df.to_csv(csv_buffer, index=False)
            st.download_button(
                "📥 Download All Predictions (CSV)",
                data=csv_buffer.getvalue(),
                file_name=f"predictions_{start_date}_{end_date}.csv",
                mime="text/csv"
            )
            st.caption("CSV contains every individual prediction from the model")
        
        with col2:
            cmd = f'python predict_heatmaps.py --model {model_path} --start "{start_date}" --end "{end_date}"'
            if zone_mode == "Single Zone":
                cmd += f' --zone {selected_zones[0]} --mode date_hour'
            else:
                cmd += ' --mode all'
            st.code(cmd, language="bash")
    
    else:
        # Welcome Screen
        st.markdown("""
        <div class="info-box">
            <p>👋 <strong>Welcome to ICABBI HeatMap Display!</strong></p>
            <p>Select zones, dates, and heatmap type in the sidebar, then click <strong>Generate Heatmap</strong>.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Explanation
        with st.expander("🧠 How the Prediction System Works", expanded=True):
            st.markdown("""
            **Step 1: Model Prediction**
            - For each combination of (Zone, Date, Hour), the model predicts a **pickup count**
            - Example: `NR1 + Feb 15 + 9AM → Model predicts: 18 pickups`
            
            **Step 2: Heatmap Aggregation**
            - **Date × Hour (Single Zone)**: Shows EXACT predicted counts - no aggregation needed!
            - **Zone × Hour / Day × Hour**: Multiple days must be combined:
              - **SUM**: Total pickups across all days (e.g., 7 days × ~15/day = 105 total)
              - **AVERAGE**: Typical pickups per day (e.g., ~15 pickups per day at 9AM)
            
            **Recommendation:**
            - Use **"Date × Hour (Single Zone)"** to see actual model predictions clearly
            - Use **SUM** when you want total volume for planning
            - Use **AVERAGE** when comparing typical daily patterns
            """)
        
        # Zone Reference
        with st.expander("📍 Zone Reference Guide (All 65 Zones)"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**Norwich & Norfolk (NR)**")
                for code, name in ZONE_DATA.items():
                    if code.startswith("NR"):
                        st.markdown(f"• `{code}` - {name}")
            
            with col2:
                st.markdown("**Ipswich & Suffolk (IP)**")
                for code, name in ZONE_DATA.items():
                    if code.startswith("IP"):
                        st.markdown(f"• `{code}` - {name}")
                st.markdown("**King's Lynn (PE)**")
                for code, name in ZONE_DATA.items():
                    if code.startswith("PE"):
                        st.markdown(f"• `{code}` - {name}")
            
            with col3:
                st.markdown("**London & Other**")
                for code, name in ZONE_DATA.items():
                    if not (code.startswith("NR") or code.startswith("IP") or code.startswith("PE")):
                        st.markdown(f"• `{code}` - {name}")
    
    # Footer
    st.markdown("""<div class="footer">🚖 ICABBI HeatMap Display | Taxi Demand Prediction System</div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()