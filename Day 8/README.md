# Day 8 - Why Indian Startups Fail

This day analyzes startup failure reasons, survival patterns, and failure story text using real startup data and NLP.

## What it shows
- Top failure reasons in India vs global benchmarks.
- Survival curves by sector.
- Funding stage where most startups fail.
- NLP terms and topics from failure post-mortems.
- A startup risk simulator.

## Run
```powershell
& 'd:/21 Days Projects - Daywise/.venv/Scripts/python.exe' 'Day 8/day8.py'
```

## Insights discovered

- Output image: `india_os_day8_startups.png`
- Top failure reason in India: Ran out of cash / failed to raise — 42%
- Biggest India-vs-global gap: Regulatory/legal challenges — India 26% vs Global 18% (+8pp)
- Fastest failing sector: Foodtech (median 1.8 years)
- Slowest failing sector: SaaS (median 5.1 years)
- Most failures at stage: Bootstrapped (34.8%)
- Top NLP term in failure stories: `wrong` (score: 0.0967)
- Simulator results:
  - Well-funded SaaS: Risk 33/100, Survival 67.0%
  - Solo Foodtech: Risk 95/100, Survival 5.0%
  - Edtech Series A: Risk 56/100, Survival 44.0%

These numbers are the exact values printed by `day8.py` after the charts are generated.