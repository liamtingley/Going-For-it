"""03_figures.py - static figures for the slides/report (figures/*.png)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
r = json.load(open(ROOT / "data/processed/results.json"))
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8984", "#ecebe7"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a8a7a1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#d6d5d0",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 16, "axes.titlelocation": "left",
                     "figure.facecolor": "white"})

def pctfmt(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

# A. trend ----------------------------------------------------------------
s = pd.DataFrame(r["season"])
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.plot(s.season, s.rate, color=INK2, lw=2.5, marker="o", ms=6, mec="white")
ax.plot(s.season, s.neutral_rate, color=BLUE, lw=2.5, marker="o", ms=6, mec="white")
for y, lab, c in [(s.rate.iloc[-1], "All 4th downs  23%", INK2),
                  (s.neutral_rate.iloc[-1], "Neutral situations  17%", BLUE)]:
    ax.annotate(lab, (2025, y), xytext=(10, 0), textcoords="offset points", va="center",
                color=c, fontsize=12, fontweight="bold")
ax.axvspan(2017.5, 2021.5, color=ORANGE, alpha=.07, lw=0)
ax.text(2019.5, 0.245, "2018–21: the jump", ha="center", color="#c4441b", fontsize=11, fontweight="bold")
ax.set_xlim(2009.5, 2025.5); ax.set_ylim(0, 0.26); pctfmt(ax)
ax.set_xticks(range(2010, 2026, 2)); ax.set_xlabel("Season"); ax.set_ylabel("Fourth-down attempt rate")
ax.set_title("Attempt rate nearly doubled, 2010 → 2025", pad=12)
fig.subplots_adjust(right=0.70, left=0.09, bottom=0.12, top=0.9)
fig.savefig(FIG / "fig_trend.png"); plt.close(fig)

# B. change heatmap -------------------------------------------------------
FIELD = ["Own 1-25", "Own 26-49", "Midfield (O50-D40)", "Opp 39-20", "Red zone (Opp 19-1)"]
FL = ["Own 1–25", "Own 26–49", "Midfield", "Opp 39–20", "Red zone"]
DIST = ["11+", "7-10", "4-6", "2-3", "1"]
DL = ["11+ yd", "7–10 yd", "4–6 yd", "2–3 yd", "1 yd"]
h = pd.DataFrame(r["heat_change"]).set_index(["field_bin", "dist_bin"])
M = np.array([[h.loc[(f, d), "change_pts"] for f in FIELD] for d in DIST])
E = np.array([[h.loc[(f, d), "rate_2010-14"] for f in FIELD] for d in DIST])
Lt = np.array([[h.loc[(f, d), "rate_2021-25"] for f in FIELD] for d in DIST])
cmap = LinearSegmentedColormap.from_list("dv", ["#256abf", "#f2f1ee", "#c4441b"])
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -15, 45), aspect="auto")
for i in range(5):
    for j in range(5):
        v = M[i, j]; col = "white" if v > 28 else INK
        ax.text(j, i - .13, f"{'+' if v >= 0.5 else ''}{v:.0f} pts", ha="center", va="center",
                fontsize=13, fontweight="bold", color=col)
        ax.text(j, i + .2, f"{E[i,j]:.0%} → {Lt[i,j]:.0%}", ha="center", va="center", fontsize=10,
                color=col if v > 28 else INK2)
ax.set_xticks(range(5), FL); ax.set_yticks(range(5), DL)
ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, 5), minor=True)
ax.grid(which="minor", color="white", lw=3); ax.tick_params(which="both", length=0)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_xlabel("Field position (offense driving →)"); ax.set_ylabel("Yards to go")
ax.set_title("Change in attempt rate, 2010–14 → 2021–25 (percentage points)", pad=12)
cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.02); cb.outline.set_visible(False)
cb.set_label("pts", color=INK2)
fig.tight_layout(); fig.savefig(FIG / "fig_heat_change.png"); plt.close(fig)

# C. by distance grouped bars ----------------------------------------------
d = pd.DataFrame(r["by_dist"]).set_index("dist_bin").loc[["1", "2-3", "4-6", "7-10", "11+"]]
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
x = np.arange(5); w = .36
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
b1 = ax.bar(x - w/2 - .01, d["rate_2010-14"], w, color=GRAY, label="2010–14")
b2 = ax.bar(x + w/2 + .01, d["rate_2021-25"], w, color=BLUE, label="2021–25")
for i, (a, b) in enumerate(zip(d["rate_2010-14"], d["rate_2021-25"])):
    ax.text(i - w/2, a + .012, f"{a:.0%}", ha="center", fontsize=11, color=INK2)
    ax.text(i + w/2, b + .012, f"{b:.0%}", ha="center", fontsize=11, color=INK, fontweight="bold")
    ax.text(i, max(a, b) + .075, f"+{(b-a)*100:.0f} pts", ha="center", fontsize=12,
            color="#c4441b" if b - a > .1 else INK3, fontweight="bold")
ax.set_xticks(x, ["4th & 1", "2–3 yd", "4–6 yd", "7–10 yd", "11+ yd"]); pctfmt(ax)
ax.set_ylim(0, .85); ax.set_ylabel("Attempt rate"); ax.set_xlabel("Yards to go")
ax.legend(frameon=False, loc="upper right")
ax.set_title("The change is concentrated in short yardage", pad=12)
fig.tight_layout(); fig.savefig(FIG / "fig_by_distance.png"); plt.close(fig)

# D. conversion success stayed flat ----------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200)
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.plot(s.season, s.conv_rate, color=BLUE, lw=2.5, marker="o", ms=6, mec="white")
ax.axhline(.5, color=INK3, lw=1, ls=":")
ax.set_ylim(.3, .7); pctfmt(ax); ax.set_xticks(range(2010, 2026, 2))
ax.set_ylabel("Conversion rate on attempts"); ax.set_xlabel("Season")
ax.set_title("More attempts, but success rate did not fall", pad=12)
fig.tight_layout(); fig.savefig(FIG / "fig_conversion.png"); plt.close(fig)

# E. team attempt rate, 2010-14 vs 2021-25 (dumbbell) -----------------------
tp = pd.DataFrame(r["team_period"]).sort_values("2021-25")
fig, ax = plt.subplots(figsize=(10, 7), dpi=200)
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
y = np.arange(len(tp))
ax.hlines(y, tp["2010-14"], tp["2021-25"], color="#d6d5d0", lw=2.5)
ax.scatter(tp["2010-14"], y, color=GRAY, s=36, zorder=3, label="2010–14")
ax.scatter(tp["2021-25"], y, color=BLUE, s=36, zorder=3, label="2021–25")
ax.set_yticks(y, tp.posteam); ax.tick_params(axis="y", labelsize=9)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlim(0.05, 0.34); ax.set_xlabel("Fourth-down attempt rate")
ax.legend(frameon=False, loc="lower right")
ax.set_title("All 32 teams go for it more than in 2010–14", pad=12)
fig.tight_layout(); fig.savefig(FIG / "fig_team_change.png"); plt.close(fig)

# F. change heatmap drawn on a football field ----------------------------------
# x = yards from the offense's own goal line (0-100), so each column is as wide as
# the stretch of field it covers. Rows are yards to go.
EDGES = [0, 25.5, 49.5, 60.5, 80.5, 100]
TURF, TURF_D, LINE = "#3d7a3a", "#2f6330", "#ffffff"
ROWS = ["1", "2-3", "4-6", "7-10", "11+"]          # bottom -> top
ROWL = ["4th & 1", "2–3 yd", "4–6 yd", "7–10 yd", "11+ yd"]
fig, ax = plt.subplots(figsize=(12, 5.8), dpi=200)
ax.set_xlim(-10, 110); ax.set_ylim(-0.9, 5.75); ax.axis("off")
# turf, end zones
ax.add_patch(plt.Rectangle((-10, 0), 120, 5, color=TURF, zorder=0))
for x0, lab in [(-10, "OWN END ZONE"), (100, "OPP END ZONE")]:
    ax.add_patch(plt.Rectangle((x0, 0), 10, 5, color=TURF_D, zorder=1))
    ax.text(x0 + 5, 2.5, lab, rotation=90 if x0 < 0 else 270, ha="center", va="center",
            color="white", fontsize=12, fontweight="bold", alpha=.85, zorder=2)
# cells
for j, f in enumerate(FIELD):
    for i, dbin in enumerate(ROWS):
        v = h.loc[(f, dbin), "change_pts"]
        e, l = h.loc[(f, dbin), "rate_2010-14"], h.loc[(f, dbin), "rate_2021-25"]
        x0, x1 = EDGES[j], EDGES[j + 1]
        ax.add_patch(plt.Rectangle((x0, i), x1 - x0, 1, facecolor=cmap(TwoSlopeNorm(0, -15, 45)(v)),
                                   edgecolor="white", lw=1.2, alpha=.96, zorder=2))
        col = "white" if v > 28 else INK
        ax.text((x0 + x1) / 2, i + .62, f"{'+' if v >= 0.5 else ''}{v:.0f}", ha="center", va="center",
                fontsize=14, fontweight="bold", color=col, zorder=4)
        ax.text((x0 + x1) / 2, i + .28, f"{e:.0%}→{l:.0%}", ha="center", va="center", fontsize=8.5,
                color=col if v > 28 else INK2, zorder=4)
# yard lines + hash marks over the cells
for yd in range(0, 101, 5):
    ax.plot([yd, yd], [0, 5], color=LINE, lw=2.2 if yd % 10 == 0 else .8,
            alpha=.9 if yd in (0, 100) else .45, zorder=3)
for yd in range(1, 100):
    for yy in (0, 5):
        ax.plot([yd, yd], [yy, yy + (.08 if yy == 0 else -.08)], color=LINE, lw=.6, alpha=.6, zorder=3)
# yard numbers above and below the field
for yd in range(10, 100, 10):
    n = yd if yd <= 50 else 100 - yd
    for yy in (-0.22, 5.22):
        ax.text(yd, yy, str(n), ha="center", va="center", fontsize=11, color=INK2, fontweight="bold")
# zone labels and row labels
for j, lab in enumerate(FL):
    ax.text((EDGES[j] + EDGES[j + 1]) / 2, -0.6, lab, ha="center", va="center", fontsize=10.5, color=INK2)
for i, lab in enumerate(ROWL):
    ax.text(-11.5, i + .5, lab, ha="right", va="center", fontsize=11, color=INK2)
ax.annotate("", xy=(72, 5.55), xytext=(38, 5.55),
            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5))
ax.text(55, 5.55, " offense driving ", ha="center", va="center", fontsize=10, color=INK2,
        bbox=dict(fc="white", ec="none", pad=1))
ax.set_title("Change in attempt rate on the field, 2010–14 → 2021–25 (percentage points)",
             pad=4, x=0.02, ha="left")
fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.02)
fig.savefig(FIG / "fig_heat_field.png"); plt.close(fig)

# G. robustness: 2025-vs-2010 odds ratio under each model ----------------------
rb = pd.DataFrame(r["robustness"])
fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200)
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
yy = np.arange(len(rb))[::-1]
ax.hlines(yy, rb.ci_low, rb.ci_high, color=BLUE, lw=3, alpha=.35)
ax.scatter(rb.or_2025, yy, color=BLUE, s=70, zorder=3)
for yv, (_, row) in zip(yy, rb.iterrows()):
    ax.text(row.ci_high + .05, yv, f"{row.or_2025:.2f}×  ({row.ci_low:.2f}–{row.ci_high:.2f})",
            va="center", fontsize=11, color=INK2)
ax.axvline(1, color=INK3, lw=1, ls=":")
ax.set_yticks(yy, rb.model); ax.set_xlim(0.8, 4.0)
ax.set_xlabel("Odds of going for it, 2025 vs 2010 (95% CI)")
ax.set_title("The 2025 jump survives every control", pad=12)
fig.tight_layout(); fig.savefig(FIG / "fig_robustness.png"); plt.close(fig)

# H. same head coach, both eras ------------------------------------------------
cb_ = pd.DataFrame(r["coach_both_periods"]).sort_values("2021-25")
fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
yy = np.arange(len(cb_))
ax.hlines(yy, cb_["2010-14"], cb_["2021-25"], color="#d6d5d0", lw=2.5)
ax.scatter(cb_["2010-14"], yy, color=GRAY, s=40, zorder=3, label="2010–14")
ax.scatter(cb_["2021-25"], yy, color=BLUE, s=40, zorder=3, label="2021–25")
ax.set_yticks(yy, cb_.coach); ax.tick_params(axis="y", labelsize=10)
ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("Fourth-down attempt rate"); ax.legend(frameon=False, loc="lower right")
ax.set_title(f"All {len(cb_)} head coaches active in both eras became more aggressive", pad=12)
fig.tight_layout(); fig.savefig(FIG / "fig_coach_change.png"); plt.close(fig)
