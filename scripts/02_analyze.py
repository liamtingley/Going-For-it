"""
02_analyze.py
Fourth-down attempt-rate analysis.

1. League attempt rate by season (all plays, and 'neutral' situations)
2. Situation breakdowns: field position x distance, score, time; early vs late period
3. Situation-adjusted trend (direct standardization to the pooled 2010-25 situation mix)
4. Team-level attempt rates, 2010-14 vs 2021-25
5. Exports aggregated JSON for the D3 web app.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
WEB = ROOT / "web" / "data"
WEB.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(P / "fourth_downs.csv")

EARLY, LATE = (2010, 2014), (2021, 2025)
df["period"] = np.select([df.season.between(*EARLY), df.season.between(*LATE)],
                         ["2010-14", "2021-25"], "2015-20")
res = {}

# 1. season trend -----------------------------------------------------------
season = df.groupby("season").agg(opps=("go", "size"), go=("go", "sum"))
season["rate"] = season.go / season.opps
neu = df[df.neutral == 1].groupby("season").agg(n_opps=("go", "size"), n_go=("go", "sum"))
season = season.join(neu)
season["neutral_rate"] = season.n_go / season.n_opps
# success rate of attempts
succ = df[df.go == 1].groupby("season").fourth_down_converted.mean()
season["conv_rate"] = succ
print(season.round(3))
res["season"] = season.reset_index().round(4).to_dict("records")

# 2. situation breakdowns, early vs late ------------------------------------
def by(cols, d=df):
    g = d.groupby(cols).agg(opps=("go", "size"), go=("go", "sum")).reset_index()
    g["rate"] = g.go / g.opps
    return g

sub = df[df.period != "2015-20"]
for name, cols in [("dist", ["dist_bin"]), ("field", ["field_bin"]),
                   ("score", ["score_bin"]), ("time", ["time_bin"])]:
    t = by(["period"] + cols, sub).pivot_table(index=cols, columns="period",
                                               values=["rate", "opps"])
    t["change_pts"] = (t[("rate", "2021-25")] - t[("rate", "2010-14")]) * 100
    print("\n", name); print(t.round(3))
    t.columns = ["_".join(c).strip("_") for c in t.columns]
    res["by_" + name] = t.reset_index().round(4).to_dict("records")

hm = by(["period", "field_bin", "dist_bin"], sub).pivot_table(
    index=["field_bin", "dist_bin"], columns="period", values=["rate", "opps"])
hm["change_pts"] = (hm[("rate", "2021-25")] - hm[("rate", "2010-14")]) * 100
hm.columns = ["_".join(c).strip("_") for c in hm.columns]
hm = hm.reset_index()
print("\nheatmap cells, biggest change (opps>=100 both):")
print(hm[(hm["opps_2010-14"] >= 100) & (hm["opps_2021-25"] >= 100)]
      .sort_values("change_pts", ascending=False).round(3).head(8))
res["heat_change"] = hm.round(4).to_dict("records")

# 4th & 1 / short-yardage spotlight
s1 = by(["season"], df[(df.ydstogo <= 2) & (df.yardline_100.between(40, 60))])
res["short_midfield"] = s1.round(4).to_dict("records")
print("\n4th & 1-2 near midfield:", s1[["season", "rate"]].round(3).to_string(index=False))

# 3. situation-adjusted trend ----------------------------------------------
# Logistic regression with season fixed effects + situation controls; the adjusted
# rate for season s = mean predicted P(go) if every play in the data had season = s.
lr = smf.logit("go ~ C(season) + C(field_bin) + C(dist_bin) + C(score_bin) + C(time_bin)",
               data=df).fit(disp=0)
base = df.copy()
adj_rates = {}
for s in range(2010, 2026):
    base["season"] = s
    adj_rates[s] = lr.predict(base).mean()

season_adj = pd.Series(adj_rates, name="adj_rate")
odds = np.exp(lr.params["C(season)[T.2025]"])
print("\nsituation-adjusted rate:\n", season_adj.round(3))
print("adjusted odds ratio 2025 vs 2010:", round(odds, 2))
res["season_adjusted"] = [{"season": int(k), "adj_rate": round(v, 4)} for k, v in adj_rates.items()]
res["odds_ratio_2025_vs_2010"] = round(float(odds), 2)

# 4. Team-level rates -------------------------------------------------------
team = df.groupby(["season", "posteam"]).agg(opps=("go", "size"), go=("go", "sum")).reset_index()
team["rate"] = team.go / team.opps
per = df[df.period != "2015-20"].groupby(["posteam", "period"]).agg(opps=("go", "size"), go=("go", "sum"))
per["rate"] = per.go / per.opps
tp = per.rate.unstack()
tp["change_pts"] = (tp["2021-25"] - tp["2010-14"]) * 100
tp = tp.sort_values("2021-25", ascending=False)
print("\nteam attempt rate, 2010-14 vs 2021-25:\n", tp.round(3))
print("teams that increased:", (tp.change_pts > 0).sum(), "of", len(tp))
res["team_period"] = tp.reset_index().round(4).to_dict("records")
# spread of team rates: are teams more different from each other now?
spread = team.groupby("season").rate.std()
res["team_rate_sd"] = spread.round(4).to_dict()
print("\nteam rate SD by season:\n", spread.round(3))

# 5. web export -------------------------------------------------------------
agg = (df.groupby(["season", "posteam", "field_bin", "dist_bin", "score_bin", "time_bin"])
         .agg(n=("go", "size"), g=("go", "sum")).reset_index())
keys = ["season", "posteam", "field_bin", "dist_bin", "score_bin", "time_bin", "n", "g"]
json.dump({"cols": keys, "rows": agg[keys].values.tolist()},
          open(WEB / "fourth_down_agg.json", "w"), separators=(",", ":"), default=int)
team.round(3).to_csv(P / "team_season.csv", index=False)
json.dump(res, open(P / "results.json", "w"), indent=1, default=float)
print("\nweb rows:", len(agg))
