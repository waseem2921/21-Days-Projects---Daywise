# Day 7 - IPL Auction Simulator

This day builds a value model for IPL players and runs a budgeted auction simulator.

## What it shows
- Value score vs auction price scatter (identify undervalued players).
- Performance radar for top undervalued players.
- Team budget efficiency ranking.
- An auction simulator that builds an optimal squad given a budget.

## Run
```powershell
& 'd:/21 Days Projects - Daywise/.venv/Scripts/python.exe' 'Day 7/day7.py'
```

## Insights discovered

- Output image: `india_os_day7_ipl.png`
- Key numbers (for LinkedIn post):
 - Output image: `india_os_day7_ipl.png`
 - Key numbers (for LinkedIn post):
   - Total players in database: 48
   - Undervalued: 10
   - Overvalued: 8
   - Top undervalued players (top 5):
     - Rinku Singh — ₹0.55Cr — Value: 0.778 — Paid ₹7.9Cr UNDER expected
     - Tilak Varma — ₹1.70Cr — Value: 0.586 — Paid ₹6.9Cr UNDER expected
     - Kuldeep Yadav — ₹2.00Cr — Value: 0.665 — Paid ₹6.5Cr UNDER expected
     - Arshdeep Singh — ₹4.00Cr — Value: 0.976 — Paid ₹4.4Cr UNDER expected
     - Yashasvi Jaiswal — ₹4.00Cr — Value: 0.792 — Paid ₹4.5Cr UNDER expected
   - Top overvalued players (top 3):
     - Sam Curran — ₹18.50Cr — Paid ₹9.9Cr OVER expected
     - Cameron Green — ₹17.50Cr — Paid ₹8.9Cr OVER expected
     - Ben Stokes — ₹16.25Cr — Paid ₹7.6Cr OVER expected
   - Simulator (₹90Cr budget example):
     - Squad size: 11
     - Total spent: ₹33.25Cr
     - Remaining: ₹56.75Cr
     - Total value: 6.776
     - Example optimal squad (top players): Arshdeep Singh, Yashasvi Jaiswal, Rinku Singh, Kuldeep Yadav, Shivam Dube, Tilak Varma, R Ashwin, Priyam Garg, Umran Malik, T Natarajan, Shahbaz Ahmed

These exact numbers were printed by `day7.py` when the model and simulator ran.
