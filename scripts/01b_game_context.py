"""
01b_game_context.py
Attach game-level context to each team-game so the regression can control for
who was making the call and the conditions they faced.

Source: nflverse games table (https://github.com/nflverse/nfldata, data/games.csv)
Input : data/external/games.csv   (downloaded automatically if missing)
        data/processed/fourth_downs.csv
Output: data/processed/game_context.csv  (one row per game_id x posteam)

Columns added
  coach        offense's head coach that game (decision-maker)
  home         1 if the offense is the home team
  roof_type    "Indoor" (dome / closed roof) or "Outdoor" (outdoors / open roof)
  wind_bin     "Indoor", "Calm (<10 mph)", "Breezy (10-14)", "Windy (15+)", "Unknown"
  spread       pregame point spread from the offense's view (+ = offense favored)
  spread_bin   "Big underdog (7+)", "Underdog (3-6.5)", "Close (<3)",
               "Favorite (3-6.5)", "Big favorite (7+)"
"""
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT, P = ROOT / "data" / "external", ROOT / "data" / "processed"
EXT.mkdir(parents=True, exist_ok=True)
URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
TEAM_MAP = {"STL": "LA", "LAR": "LA", "SD": "LAC", "OAK": "LV", "JAC": "JAX"}

src = EXT / "games.csv"
if not src.exists():
    print("downloading", URL)
    urllib.request.urlretrieve(URL, src)

g = pd.read_csv(src)
g = g[g.season.between(2010, 2025) & (g.game_type == "REG")].copy()
for c in ["home_team", "away_team"]:
    g[c] = g[c].replace(TEAM_MAP)

fd = pd.read_csv(P / "fourth_downs.csv", usecols=["game_id", "posteam"]).drop_duplicates()
m = fd.merge(g[["game_id", "home_team", "away_team", "home_coach", "away_coach",
                "roof", "wind", "spread_line"]], on="game_id", how="left", validate="many_to_one")
assert m.home_team.notna().all(), "some fourth-down games not found in games.csv"

m["home"] = (m.posteam == m.home_team).astype(int)
m["coach"] = np.where(m.home == 1, m.home_coach, m.away_coach)
m["roof_type"] = np.where(m.roof.isin(["dome", "closed"]), "Indoor", "Outdoor")
m["wind_bin"] = np.select(
    [m.roof_type == "Indoor", m.wind.isna(), m.wind < 10, m.wind < 15],
    ["Indoor", "Unknown", "Calm (<10 mph)", "Breezy (10-14)"], "Windy (15+)")
# nflverse spread_line is from the home team's view (+ = home favored)
m["spread"] = np.where(m.home == 1, m.spread_line, -m.spread_line)
m["spread_bin"] = pd.cut(m.spread, [-99, -7, -3, 3, 7, 99], right=False,
                         labels=["Big underdog (7+)", "Underdog (3-6.5)", "Close (<3)",
                                 "Favorite (3-6.5)", "Big favorite (7+)"]).astype(str)

out = m[["game_id", "posteam", "coach", "home", "roof_type", "wind_bin", "spread", "spread_bin"]]
out.to_csv(P / "game_context.csv", index=False)
print(f"{len(out):,} team-games, {out.coach.nunique()} head coaches")
print(out.wind_bin.value_counts())
