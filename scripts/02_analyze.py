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
WEB = ROOT / "docs" / "data"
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

# 3b. Robustness: teams, head coaches, and game conditions ------------------
# Is the rise just a few aggressive teams/coaches entering the league? Add team or
# head-coach fixed effects; then add home field, wind, and the pregame spread.
# If the season effect survives coach fixed effects, the change happened *within*
# coaches, not only because the coaching pool turned over.
ctx = pd.read_csv(P / "game_context.csv")
dfc = df.merge(ctx, on=["game_id", "posteam"], how="left", validate="many_to_one")
SIT = "C(field_bin) + C(dist_bin) + C(score_bin) + C(time_bin)"
COND = ("home + C(wind_bin, Treatment('Calm (<10 mph)'))"
        " + C(spread_bin, Treatment('Close (<3)'))")
models = {
    "Situation only":                 f"go ~ C(season) + {SIT}",
    "+ team fixed effects":           f"go ~ C(season) + {SIT} + C(posteam)",
    "+ head-coach fixed effects":     f"go ~ C(season) + {SIT} + C(coach)",
    "+ coach FE + home, wind, spread": f"go ~ C(season) + {SIT} + C(coach) + {COND}",
}
rob, fits = [], {}
for name, f in models.items():
    m = smf.logit(f, data=dfc).fit(disp=0, maxiter=200)
    fits[name] = m
    lo, hi = np.exp(m.conf_int().loc["C(season)[T.2025]"])
    rob.append({"model": name, "or_2025": round(float(np.exp(m.params["C(season)[T.2025]"])), 2),
                "ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2),
                "pseudo_r2": round(float(m.prsquared), 3), "aic": round(float(m.aic)),
                "n_params": int(len(m.params))})
rob = pd.DataFrame(rob)
print("\nrobustness: odds ratio of going for it, 2025 vs 2010\n", rob.to_string(index=False))
res["robustness"] = rob.to_dict("records")

# situation-adjusted trend from the full model (coach FE + conditions)
full = fits["+ coach FE + home, wind, spread"]
base = dfc.copy()
adj_full = {}
for s in range(2010, 2026):
    base["season"] = s
    adj_full[s] = full.predict(base).mean()
res["season_adjusted_full"] = [{"season": int(k), "adj_rate": round(v, 4)} for k, v in adj_full.items()]

# game-condition effects (odds ratios) from the full model
cond = []
for p in full.params.index:
    if p == "home" or "wind_bin" in p or "spread_bin" in p:
        lab = "Home team" if p == "home" else p.split("[T.")[1].rstrip("]")
        lo, hi = np.exp(full.conf_int().loc[p])
        cond.append({"term": lab, "odds_ratio": round(float(np.exp(full.params[p])), 2),
                     "ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2),
                     "p": round(float(full.pvalues[p]), 3)})
print("\ngame conditions (vs calm wind, close spread, away):\n", pd.DataFrame(cond).to_string(index=False))
res["conditions"] = cond

# coach aggressiveness net of season, situation and conditions (coaches with 150+ opps)
copps = dfc.groupby("coach").agg(opps=("go", "size"), go=("go", "sum"),
                                 first=("season", "min"), last=("season", "max"))
ce = pd.Series({k.split("[T.")[1].rstrip("]"): v for k, v in full.params.items()
                if k.startswith("C(coach)")}, name="log_odds")
ref = sorted(dfc.coach.unique())[0]           # reference coach has effect 0
ce[ref] = 0.0
ce = copps.join(ce).query("opps >= 150")
ce["rel_odds"] = np.exp(ce.log_odds - np.average(ce.log_odds, weights=ce.opps))
ce = ce.sort_values("rel_odds", ascending=False)
print("\nmost / least aggressive head coaches (odds vs average coach):")
print(ce.head(8).round(2)); print(ce.tail(5).round(2))
res["coach_effects"] = ce.reset_index().rename(columns={"index": "coach"}).round(3).to_dict("records")

# within-coach change: coaches who called plays in both periods
both = (dfc[dfc.period != "2015-20"].groupby(["coach", "period"]).agg(opps=("go", "size"), go=("go", "sum"))
        .assign(rate=lambda t: t.go / t.opps).rate.unstack().dropna())
both = both.join(dfc[dfc.period != "2015-20"].groupby("coach").size().rename("opps"))
both["change_pts"] = (both["2021-25"] - both["2010-14"]) * 100
both = both.sort_values("change_pts", ascending=False)
print("\nsame coach, 2010-14 vs 2021-25:\n", both.round(3))
res["coach_both_periods"] = both.reset_index().round(4).to_dict("records")

# web: coaches in both periods (rate + opportunities per period) and the headline odds ratio
cn = (dfc[dfc.period != "2015-20"].groupby(["coach", "period"]).size().unstack())
web_coach = [{"coach": c, "e": round(float(row["2010-14"]), 4), "en": int(cn.loc[c, "2010-14"]),
              "l": round(float(row["2021-25"]), 4), "ln": int(cn.loc[c, "2021-25"])}
             for c, row in both.iterrows()]
rb = rob.set_index("model")
json.dump({"coaches": web_coach,
           "or_situation": float(rb.loc["Situation only", "or_2025"]),
           "or_coach": float(rb.loc["+ head-coach fixed effects", "or_2025"]),
           "or_full": float(rb.loc["+ coach FE + home, wind, spread", "or_2025"]),
           "robustness": rob[["model", "or_2025", "ci_low", "ci_high"]].to_dict("records"),
           "ci_full": [float(rb.loc["+ coach FE + home, wind, spread", "ci_low"]),
                       float(rb.loc["+ coach FE + home, wind, spread", "ci_high"])]},
          open(WEB / "coaches.json", "w"), indent=1)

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
# n = opportunities, g = go-for-it attempts, nn / ng = the same in neutral situations,
# c = attempts that converted (for the conversion-rate view)
df["nn_"] = df.neutral
df["ng_"] = df.go * df.neutral
df["c_"] = (df.go * df.fourth_down_converted.fillna(0)).astype(int)
agg = (df.groupby(["season", "posteam", "field_bin", "dist_bin", "score_bin", "time_bin"])
         .agg(n=("go", "size"), g=("go", "sum"), nn=("nn_", "sum"), ng=("ng_", "sum"), c=("c_", "sum"))
         .reset_index())
keys = ["season", "posteam", "field_bin", "dist_bin", "score_bin", "time_bin", "n", "g", "nn", "ng", "c"]
json.dump({"cols": keys, "rows": agg[keys].values.tolist()},
          open(WEB / "fourth_down_agg.json", "w"), separators=(",", ":"), default=int)
team.round(3).to_csv(P / "team_season.csv", index=False)
json.dump(res, open(P / "results.json", "w"), indent=1, default=float)
print("\nweb rows:", len(agg))
