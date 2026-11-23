# Going for It: NFL Fourth-Down Decisions, 2010–2025

How has the rate at which NFL teams go for it on fourth down changed from 2010 to 2025, and in which situations did it change most?

## Repository layout

```
scripts/01_preprocess.py   raw play-by-play -> data/processed/fourth_downs.csv
scripts/02_analyze.py      rates, logistic regression, team rates, web JSON
scripts/03_figures.py      static figures for slides/report
data/processed/            cleaned plays, cleaning log, team-season table, results.json
web/                       D3.js app (index.html, lib/d3.min.js, data/fourth_down_agg.json)
figures/                   PNG charts
```

## Data

- Source: nflverse play-by-play, https://github.com/nflverse/nflverse-data (license CC-BY 4.0).
- Raw files are not committed (about 330 MB). To download them:

```bash
mkdir -p data/raw && cd data/raw
for y in $(seq 2010 2025); do
  curl -sSLO https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_$y.parquet
  mv play_by_play_$y.parquet pbp_$y.parquet
done
```

## Reproduce

```bash
pip install pandas pyarrow statsmodels matplotlib
python scripts/01_preprocess.py
python scripts/02_analyze.py
python scripts/03_figures.py
```

## Preprocessing decisions

| Step | Rows |
|---|---|
| All plays 2010–2025 | 770,335 |
| Regular season | 737,115 |
| Fourth down | 64,169 |
| Run / pass / punt / field goal (drops `no_play`, kneels, spikes) | 60,679 |
| Missing key fields | 0 |

- Decision: run or pass = go (fake punts and fake field goals count as go), punt, or field goal.
- Relocated teams standardized: STL/LAR→LA, SD→LAC, OAK→LV.
- Bins: field position (5), yards to go (5), score differential (5), time (Q1–Q3, Q4, OT).
- "Neutral" subset: regulation, win probability 10–90%, more than 120 s left in the half.
- Outliers: none removed. Every real decision is kept. Small cells (<20 plays) are flagged in the app.

## Methods

1. Attempt rate = go ÷ (go + punt + FG), by season and situation. Early period (2010–14) is compared with late (2021–25).
2. Logistic regression `go ~ C(season) + field + distance + score + time`. The situation-adjusted rate for each season is the mean predicted probability over all plays.
3. Team attempt rates, 2010–14 vs 2021–25.

## Web app (GitHub Pages)

The app is entirely in `web/` and needs only three files:

- `web/index.html`: the page and all D3 chart code
- `web/lib/d3.min.js`: the D3 library (bundled, so no internet CDN is needed)
- `web/data/fourth_down_agg.json`: the data, written by `scripts/02_analyze.py`

You do not need to run Python to use the app. Rerun the scripts only if you change the analysis.


Push the repo, then go to Settings → Pages → Deploy from branch → `main`, folder `/web` (or move `web/` contents to `/docs`).
To test locally: `cd web && python -m http.server` and open http://localhost:8000.
