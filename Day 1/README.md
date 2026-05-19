# Day 1 - Population Density by State

This day visualizes India population density by state using a choropleth map and a ranked density view.

## What it shows
- Which states are most densely populated.
- How density varies across India.
- A quick visual story for LinkedIn using Census 2011-style density data.

## Key insights
- Bihar and West Bengal sit at the top of the density chart.
- Kerala, Uttar Pradesh, and Haryana are also among the denser states.
- Arunachal Pradesh and other sparsely populated regions sit at the low end.

## Output
- `india_os_day1_density.png`

## Run
```powershell
& 'd:/21 Days Projects - Daywise/.venv/Scripts/python.exe' 'Day 1/day1.py'
```

## Insights discovered

- Output image: `india_os_day1_density.png`
- Key numbers (for LinkedIn post):
	- Top 3 most dense states: Bihar → 1,106/km²; West Bengal → 1,028/km²; Kerala → 860/km²
	- Top 3 least dense states: Arunachal Pradesh → 17/km²; Mizoram → 52/km²; Jammu and Kashmir → 56/km²
	- Density gap (max/min): 65x
	- National average density: 362 persons/km²

These numbers were printed by `day1.py` when generating the map and are ready to paste into a post.
