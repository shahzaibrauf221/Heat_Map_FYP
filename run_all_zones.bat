@echo off
cd /d D:\Ali\FYP_HEAT_MAP\FYP

call venv\Scripts\activate

REM Step 1: Make predictions.csv for ALL zones
python predict_heatmaps.py --model models\model.pkl --start "2026-01-01" --end "2026-12-31" --mode zone_day --top-zones 0 --output-dir heatmaps\_tmp

REM Step 2: Extract ALL zones into zones.txt
python -c "import pandas as pd; df=pd.read_csv(r'data\predictions.csv'); open('zones.txt','w').write('\n'.join(sorted(df['zone_id'].astype(str).unique())))"

REM Step 3: Generate per-zone Date x Hour heatmap for EACH zone
for /f %%z in (zones.txt) do (
  echo Generating heatmap for %%z
  python predict_heatmaps.py --model models\model.pkl --start "2026-01-01" --end "2026-12-31" --mode date_hour --zone %%z --output-dir heatmaps\per_zone_year_2026
)

echo Done. Check: heatmaps\per_zone_year_2026\per_zone\
pause
