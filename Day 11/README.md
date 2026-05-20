# Day 11 - Graduate Employment Sankey

This day maps where Indian graduates actually end up, using a Sankey-style flow model and mismatch metrics.

## What it shows
- Education level to employment sector flow.
- Graduate employment by field.
- State mismatch ranking.
- Wage gap by qualification.
- A simulation of employment outcomes.

## Run
```powershell
& 'd:/21 Days Projects - Daywise/.venv/Scripts/python.exe' 'Day 11/day11.py'
```

## Insights discovered

- Output image: `india_os_day11_employment.png`
- Total graduates tracked: 193 lakhs/year
- Unemployed >6 months: 33.9L (17.6%)
- Working in unrelated field: 22.8L (11.8%)
- Total mismatch: 29.4%
- Highest matched field: Medical/Health (87%)
- Lowest matched field: Arts/Humanities (38%)
- Graduate wage gap: -20.0% below expectation
- Highest mismatch state: Jharkhand (index: 0.63)
- Lowest mismatch state: Telangana (index: 0.22)
- World Bank unemployment: 4.2%
- World Bank youth unemployment: 16.0%

These are the exact values printed by `day11.py` after the Sankey and simulator outputs.