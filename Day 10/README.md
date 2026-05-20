# Day 10 - Language Extinction Survival Analysis

This day models the survival of Indian languages using a Kaplan-Meier-style analysis and projection to 2050/2100.

## What it shows
- Survival curves by UNESCO endangerment level.
- Language family risk summary.
- Projection of languages remaining through 2100.
- Survival estimates for selected languages.

## Run
```powershell
& 'd:/21 Days Projects - Daywise/.venv/Scripts/python.exe' 'Day 10/day10.py'
```

## Insights discovered

- Output image: `india_os_day10_languages.png`
- Total languages tracked: 70
- Critically endangered: 19
- Severely endangered: 7
- Languages remaining by year:
  - 2024: 70 remaining (0 lost = 0%)
  - 2030: 70 remaining (0 lost = 0%)
  - 2040: 64 remaining (6 lost = 9%)
  - 2050: 51 remaining (19 lost = 27%)
  - 2075: 41 remaining (29 lost = 41%)
  - 2100: 35 remaining (35 lost = 50%)
- Smallest speaker community: Manda (300 speakers)
- Most at-risk family: Language isolate
- Simulator results:
  - Toda (TN): 2050 17.5%, 2100 4.6%
  - Nihali (MH): 2050 9.9%, 2100 1.0%
  - Santali (JH): 2050 98.2%, 2100 60.8%
  - Koro (AR): 2050 2.5%, 2100 1.0%

The Day 10 run in this workspace used the manual KM fallback because `lifelines` was not available at runtime in the current process.