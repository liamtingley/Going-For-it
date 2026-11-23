"""
01_preprocess.py
Build a clean table of eligible fourth-down decisions, 2010-2025 regular season.

Source: nflverse play-by-play (https://github.com/nflverse/nflverse-data, CC-BY 4.0)
Input : data/raw/pbp_<season>.parquet
Output: data/processed/fourth_downs.csv  (one row per eligible 4th-down play)
        data/processed/cleaning_log.csv  (row counts at each filtering step)
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

COLS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam",
        "down", "ydstogo", "yardline_100", "play_type", "score_differential",
        "game_seconds_remaining", "half_seconds_remaining", "qtr", "wp",
        "fourth_down_converted", "fourth_down_failed", "desc"]

# Relocated franchises -> current abbreviation so a team is one line over time
TEAM_MAP = {"STL": "LA", "LAR": "LA", "SD": "LAC", "OAK": "LV", "JAC": "JAX"}

DECISION = {"run": "go", "pass": "go", "punt": "punt", "field_goal": "fg"}

log = []
frames = []
for season in range(2010, 2026):
    df = pd.read_parquet(RAW / f"pbp_{season}.parquet", columns=COLS)
    n0 = len(df)
    df = df[df.season_type == "REG"]
    n1 = len(df)
    df = df[df.down == 4]
    n2 = len(df)
    # Drop 'no_play' (pre-snap penalties / nullified plays), kneels, spikes, admin rows
    df = df[df.play_type.isin(DECISION)]
    n3 = len(df)
    # Drop rows missing a field we need for grouping
    need = ["posteam", "ydstogo", "yardline_100", "score_differential",
            "game_seconds_remaining", "half_seconds_remaining", "qtr"]
    df = df.dropna(subset=need)
    n4 = len(df)
    log.append(dict(season=season, all_plays=n0, regular_season=n1, fourth_down=n2,
                    eligible_play_type=n3, complete_fields=n4))
    frames.append(df)

df = pd.concat(frames, ignore_index=True)
df["posteam"] = df.posteam.replace(TEAM_MAP)
df["defteam"] = df.defteam.replace(TEAM_MAP)
df["decision"] = df.play_type.map(DECISION)
df["go"] = (df.decision == "go").astype(int)

# ---- situation bins -------------------------------------------------------
# yardline_100 = yards from the opponent's end zone
def field_bin(y):
    if y >= 75: return "Own 1-25"
    if y >= 51: return "Own 26-49"
    if y >= 40: return "Midfield (O50-D40)"
    if y >= 20: return "Opp 39-20"
    return "Red zone (Opp 19-1)"

def dist_bin(d):
    if d <= 1: return "1"
    if d <= 3: return "2-3"
    if d <= 6: return "4-6"
    if d <= 10: return "7-10"
    return "11+"

def score_bin(s):
    if s <= -9: return "Trail 9+"
    if s < 0: return "Trail 1-8"
    if s == 0: return "Tied"
    if s <= 8: return "Lead 1-8"
    return "Lead 9+"

def time_bin(r):
    if r.qtr >= 5: return "OT"
    if r.qtr == 4: return "Q4"
    return "Q1-Q3"

df["field_bin"] = df.yardline_100.apply(field_bin)
df["dist_bin"] = df.ydstogo.apply(dist_bin)
df["score_bin"] = df.score_differential.apply(score_bin)
df["time_bin"] = df.apply(time_bin, axis=1)

# "Neutral" = decisions not forced by desperation or clock: regulation, win prob
# 10-90%, and more than two minutes left in the half.
df["neutral"] = ((df.qtr <= 4) & df.wp.between(0.10, 0.90)
                 & (df.half_seconds_remaining > 120)).astype(int)

keep = ["game_id", "play_id", "season", "week", "posteam", "defteam", "ydstogo",
        "yardline_100", "score_differential", "game_seconds_remaining",
        "half_seconds_remaining", "qtr", "wp", "decision", "go",
        "fourth_down_converted", "field_bin", "dist_bin", "score_bin", "time_bin", "neutral"]
df[keep].to_csv(OUT / "fourth_downs.csv", index=False)
pd.DataFrame(log).to_csv(OUT / "cleaning_log.csv", index=False)

lg = pd.DataFrame(log)
print(lg.sum(numeric_only=True).drop("season"))
print("wp missing:", df.wp.isna().sum())
print("teams:", sorted(df.posteam.unique()), len(df.posteam.unique()))
print(df.decision.value_counts())
