# Day 5 - Voter Turnout Pattern

This day analyzes voter turnout, gender participation, and turnout vs competition in Indian elections.

## What it shows
- National turnout trend across Lok Sabha elections.
- State-wise turnout comparison.
- Gender gap in voting over time.
- Turnout vs winning margin scatter for constituency-level context.
- An insight card summarizing what the data reveals.

## Key insights
- 2014 and 2019 show the highest modern turnout levels in the series.
- The gender gap has narrowed a lot over time.
- Nagaland tends to lead state turnout averages.
- Jammu & Kashmir sits at the low end of turnout in the current state comparison.

## Output
- `india_os_day5_elections.png`

## Run
```powershell
& 'd:/21 Days Projects - Daywise/.venv/Scripts/python.exe' 'Day 5/day5.py'
```

## Insights discovered

- Output image: `india_os_day5_elections.png`
- Key numbers (for LinkedIn post):
	- Highest turnout election: 2019 — 67.4%
	- Lowest turnout election: 1991 — 56.7%
	- Gender gap: 1962 = 16.7pp | 2019 = -0.2pp (reduction ~16.9pp)
	- Highest avg turnout state: Nagaland (87.7%); Lowest avg turnout state: Jammu & Kashmir (37.4%)
	- Turnout vs margin correlation r = 0.212 (p=0.020)

These were printed by `day5.py` after generating the visualisation.
