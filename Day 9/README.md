# Day 9 - Flood Prediction Model

This day builds a district-level flood risk model using rainfall, elevation, river proximity, and flood history.

## What it shows
- District flood-risk map.
- Random forest feature importance.
- Flood frequency over time.
- Rainfall vs flood occurrence scatter.
- A confidence gauge for high-risk districts.

## Run
```powershell
& 'd:/21 Days Projects - Daywise/.venv/Scripts/python.exe' 'Day 9/day9.py'
```

## Insights discovered

- Output image: `india_os_day9_floods.png`
- Model accuracy: 85.0%
- ROC-AUC score: 0.857
- Cross-validation F1: 0.812 ± 0.059
- Top 3 important features:
  - Annual_Rainfall: 0.212
  - Monsoon_Rainfall: 0.165
  - River_Prox_km: 0.159
- Top 5 highest risk districts:
  - Jorhat (Assam) — 98.2%
  - Bongaigaon (Assam) — 97.7%
  - Dhubri (Assam) — 97.5%
  - Kendrapara (Odisha) — 96.9%
  - Pathanamthitta (Kerala) — 96.9%
- Flood trend: +0.41 districts/year since 1980
- Major flood years: [1988, 1998, 2004, 2008, 2013, 2017, 2019, 2020, 2022, 2023]
- Simulator results:
  - Dhubri, Assam (high risk): 98.1% flood probability → Very High
  - Rajkot, Gujarat (lower risk): 26.5% flood probability → Low
  - Alappuzha, Kerala (backwaters): 97.5% flood probability → Very High

These are the exact numbers printed by `day9.py` after training and prediction.