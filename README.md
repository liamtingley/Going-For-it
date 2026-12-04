# Going for It: NFL Fourth-Down Decisions, 2010–2025

How has the rate at which NFL teams go for it on fourth down changed from 2010 to 2025, and in which situations did it change most?

## Repository layout

```
scripts/01_preprocess.py   raw play-by-play -> data/processed/fourth_downs.csv
scripts/01b_game_context.py  head coach, home/away, wind, spread -> data/processed/game_context.csv
scripts/02_analyze.py      rates, logistic regressions (incl. team/coach controls), team rates, web JSON
scripts/03_figures.py      static figures for slides/report
data/external/games.csv    nflverse games table (coaches, roof, wind, spread)
data/processed/            cleaned plays, cleaning log, game context, team-season table, results.json
docs/                      D3.js app (index.html, lib/d3.min.js, data/fourth_down_agg.json)
figures/                   PNG charts
```

## Data

- Source: nflverse play-by-play, https://github.com/nflverse/nflverse-data (license CC-BY 4.0).
- Game context (head coaches, roof, wind, pregame spread): nflverse games table, https://github.com/nflverse/nfldata (`data/games.csv`). `01b_game_context.py` downloads it if missing.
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
python scripts/01b_game_context.py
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
3. **Robustness to teams, coaches and conditions.** The model is re-fit with (a) team fixed effects, (b) head-coach fixed effects (the offense's head coach that game, 120 coaches), and (c) coach fixed effects plus home/away, wind (indoor, calm <10 mph, 10–14, 15+), and the pregame point spread from the offense's view. With coach fixed effects, the season effect is estimated *within* coaches, so it cannot be explained by aggressive coaches replacing conservative ones.
4. Team attempt rates, 2010–14 vs 2021–25, and the same comparison for the 16 head coaches who coached in both periods.

## Results: team and coach controls

Odds of going for it in 2025 vs 2010, same situation (`figures/fig_robustness.png`):

| Model | Odds ratio | 95% CI |
|---|---|---|
| Situation only | 2.72 | 2.33–3.18 |
| + team fixed effects | 2.75 | 2.35–3.21 |
| + head-coach fixed effects | 2.57 | 2.10–3.13 |
| + coach FE + home, wind, spread | 2.57 | 2.10–3.14 |

- Controlling for teams changes almost nothing. Controlling for head coaches shrinks the effect slightly (2.72 → 2.57), so a small part of the rise comes from new, more aggressive coaches (Dan Campbell, Nick Sirianni, Brandon Staley rank highest), but most of it happened within coaches.
- All 16 head coaches who coached in both 2010–14 and 2021–25 go for it more now (`figures/fig_coach_change.png`), e.g. Ron Rivera 10% → 22%, John Harbaugh 11% → 18%, Bill Belichick 12% → 14%.
- Game conditions matter but are small next to the season effect: 15+ mph wind raises the odds of going for it by about 22% (kicking is harder), home teams are about 8% more likely, and big underdogs about 12% more likely. Indoor vs calm outdoor makes no difference.
- Team attempt rates have also spread apart: the standard deviation across teams rose from about 3–4 points (2010–16) to about 5 points (2021–25).

## Factors for further work

- **Expected-value benchmark:** compare each decision with a win-probability model (e.g. nflverse/`nfl4th` recommendations) to see whether teams now go for it *when they should*, not just more often.
- **Personnel:** quarterback quality and rushing ability (mobile QBs, "tush push"), offensive line, and the kicker's range.
- **Opponent strength:** defensive EPA per play, rather than the point spread alone.
- **Within-game context beyond bins:** timeouts left, exact win probability, playoff stakes late in the season.
- **Rule and roster changes:** e.g. the 2023–25 kickoff changes and touchback rules affect field position after a failed attempt.

## Web app (GitHub Pages)

The app is entirely in `docs/`:

- `docs/index.html`: the page and all D3 chart code
- `docs/lib/d3.min.js`: the D3 library (bundled, so no internet CDN is needed)
- `docs/data/fourth_down_agg.json` and `docs/data/coaches.json`: the data, written by `scripts/02_analyze.py`

The page opens with the motivation, research question and key findings, and ends with collapsible Data & methods and Limitations sections. It has three linked views (plus an odds-ratio chart of the regression results): the season trend line, a heatmap drawn on a football field (column widths match the yards each zone covers, with yard lines and end zones), and a connected dot plot of every team's attempt rate in 2010–14 vs 2021–25. Clicking a team in the dot plot selects it in the other two charts. The trend chart switches between attempt rate on all plays, attempt rate in neutral situations, and conversion rate on attempts. A **Teams / Head coaches** switch on the dot plot shows the 16 head coaches who coached in both periods, with a callout giving the coach-controlled odds ratio (`docs/data/coaches.json`, written by `02_analyze.py`).

You do not need to run Python to use the app. Rerun the scripts only if you change the analysis.


Push the repo, then go to Settings → Pages → Deploy from branch → `main`, folder `/docs`.
To test locally: `cd docs && python -m http.server` and open http://localhost:8000.
