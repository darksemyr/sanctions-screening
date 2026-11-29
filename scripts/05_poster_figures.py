"""Step 5: figures for the poster and the README, from the final test run.

    python scripts/05_poster_figures.py

Reads  data/processed/final_results_test.csv (written by scripts/04_evaluate.py)
       and, for the cost curve, re-scores test with the frozen pipeline
       (same code, same seed; the script checks that its numbers equal the
       saved results, so nothing new is chosen on test).
Writes reports/figures/poster-1-false-alarms.png
       reports/figures/poster-2-price-of-safety.png
       reports/figures/poster-3-cost.png

Cost assumptions (docs/decisions.md, 2026-11-29): 9,500 non-matches per
10,000 alerts; €6 (hub) and €12 (Western Europe) per false alarm.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from screening import config as C
from screening import evaluate as ev

OUT = ROOT / "reports" / "figures"
TARGET = 0.99
NON_MATCHES = 9_500                       # per 10,000 alerts (95% false alerts)
COST = {"hub": 6, "west": 12}             # € per false alarm

# Colours: older approaches in blues (light = simpler), the final model as the accent.
INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"
COLOUR = {"review_all": "#b8c4d2", "baseline": "#7fa9de", "logreg": "#4f8ad3",
          "lgbm_name": "#2f6fc0", "lgbm_full": "#c2378f"}
LABEL = {"review_all": "Review every alert", "baseline": "Name similarity only (no ML)",
         "logreg": "Logistic regression", "lgbm_name": "LightGBM, names only",
         "lgbm_full": "LightGBM, names + record (final)"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK,
                     "savefig.transparent": True, "savefig.dpi": 300})


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def fig_false_alarms(res):
    r = res[res["target_recall"] == TARGET].set_index("model")
    order = ["review_all", "baseline", "logreg", "lgbm_name", "lgbm_full"]
    vals = [1.0] + [r.loc[m, "fa_rate"] for m in order[1:]]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(order))[::-1]
    ax.barh(y, [100 * v for v in vals], height=0.6, color=[COLOUR[m] for m in order])
    for yi, v, m in zip(y, vals, order):
        ax.text(100 * v + 1.2, yi, f"{100 * v:.1f}%" if v < 1 else "100%", va="center",
                fontsize=16 if m == "lgbm_full" else 13, fontweight="bold" if m == "lgbm_full" else "normal",
                color=INK)
    ax.set_yticks(y, [LABEL[m] for m in order])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0, 112)
    ax.set_xticks([])
    style(ax)
    ax.spines["bottom"].set_visible(False)
    times = r.loc["baseline", "fa_rate"] / r.loc["lgbm_full", "fa_rate"]
    fig.text(0.01, 0.97, f"{times:.1f}× fewer false alarms than name similarity alone",
             fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.89, f"Share of non-matching pairs that still reach an analyst, at {TARGET:.0%} recall",
             fontsize=13, color=INK_2, va="top")
    fig.text(0.01, 0.01, "Test set: 53,021 pairs, 6,467 non-matching. Thresholds chosen on validation pairs.",
             fontsize=10, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.84))
    fig.savefig(OUT / "poster-1-false-alarms.png")
    plt.close(fig)


def curve_points(res):
    """False-alarm rate on test along a recall grid, for the baseline and the final model."""
    df, _ = ev.load_pairs()
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    cols = {"lgbm_full": ev.feature_columns(df)["lgbm_full"]}
    scores = ev.fit_and_score(train, {"val": val, "test": test}, cols)
    grid = np.round(np.concatenate([np.arange(0.90, 0.99, 0.005), np.arange(0.99, 0.9991, 0.001)]), 4)
    rows = []
    for m in ("baseline", "lgbm_full"):
        for r in sorted(set(grid) | {0.95, 0.98, 0.99, 0.995, 0.999}):
            t = ev.threshold_for_recall(val["y"], scores["val"][m], r)
            x = ev.evaluate_at_threshold(test["y"], scores["test"][m], t)
            rows.append({"model": m, "target_recall": r, **x})
    pts = pd.DataFrame(rows)
    # the frozen pipeline must reproduce the saved test results exactly
    for m in ("baseline", "lgbm_full"):
        for r in ev.RECALLS:
            a = pts[(pts["model"] == m) & np.isclose(pts["target_recall"], r)]["fa_rate"].iloc[0]
            b = res[(res["model"] == m) & np.isclose(res["target_recall"], r)]["fa_rate"].iloc[0]
            assert abs(a - b) < 1e-12, f"{m} at {r}: {a} != saved {b}"
    return pts


# (model, target recall) -> label offset in points and alignment; chosen so no label touches a line
LABEL_OFFSET = {("baseline", 0.95): (0, 16, "center"), ("baseline", 0.99): (-12, 4, "right"),
                ("baseline", 0.999): (-12, 0, "right"), ("lgbm_full", 0.95): (0, -16, "center"),
                ("lgbm_full", 0.99): (0, -18, "center"), ("lgbm_full", 0.999): (-12, 0, "right")}


def fig_price_of_safety(pts):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for m in ("baseline", "lgbm_full"):
        g = pts[pts["model"] == m].sort_values("target_recall")
        ax.plot(100 * g["recall_reached"], 100 * g["fa_rate"], color=COLOUR[m], lw=2.5,
                label=LABEL[m])
        for r in (0.95, 0.99, 0.999):
            p = g[np.isclose(g["target_recall"], r)].iloc[0]
            ax.plot(100 * p["recall_reached"], 100 * p["fa_rate"], "o", ms=9, color=COLOUR[m],
                    mec="white", mew=2, zorder=3)
            dx, dy, ha = LABEL_OFFSET[(m, r)]
            ax.annotate(f"{100 * p['fa_rate']:.1f}%", (100 * p["recall_reached"], 100 * p["fa_rate"]),
                        textcoords="offset points", xytext=(dx, dy), ha=ha, va="center", fontsize=12,
                        color=INK, fontweight="bold" if m == "lgbm_full" else "normal")
    ax.set_yscale("log")
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_yticks(ticks, [f"{t}%" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(89.5, 100.2)
    ax.set_xticks([90, 92, 94, 96, 98, 99, 100], ["90%", "92%", "94%", "96%", "98%", "99%", "100%"])
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_xlabel("Recall: share of true matches found")
    ax.set_ylabel("False alarms (% of non-matches)")
    style(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=12)
    fig.text(0.01, 0.97, "The price of safety", fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.905, "Every extra point of recall costs more false alarms; without ML the cost explodes",
             fontsize=13, color=INK_2, va="top")
    fig.text(0.01, 0.01, "Test set. Marked: 95%, 99% and 99.9% recall targets (thresholds from validation pairs).",
             fontsize=10, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    fig.savefig(OUT / "poster-2-price-of-safety.png")
    plt.close(fig)


def fig_cost(res):
    r = res[res["target_recall"] == TARGET].set_index("model")
    order = ["review_all", "baseline", "lgbm_full"]
    fa = {"review_all": 1.0, "baseline": r.loc["baseline", "fa_rate"], "lgbm_full": r.loc["lgbm_full", "fa_rate"]}
    hub = {m: NON_MATCHES * fa[m] * COST["hub"] for m in order}
    west = {m: NON_MATCHES * fa[m] * COST["west"] for m in order}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    y = np.arange(len(order))[::-1]
    for yi, m in zip(y, order):
        ax.barh(yi, hub[m] / 1000, height=0.55, color=COLOUR[m])
        ax.barh(yi, (west[m] - hub[m]) / 1000, left=hub[m] / 1000, height=0.55, color=COLOUR[m], alpha=0.35)
        ax.text(west[m] / 1000 + 1.5, yi, f"€{hub[m] / 1000:,.1f}k – €{west[m] / 1000:,.1f}k", va="center",
                fontsize=15 if m == "lgbm_full" else 13, fontweight="bold" if m == "lgbm_full" else "normal",
                color=INK)
    ax.set_yticks(y, [LABEL[m] for m in order])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0, max(west.values()) / 1000 * 1.32)
    ax.set_xticks([])
    style(ax)
    ax.spines["bottom"].set_visible(False)
    fig.text(0.01, 0.97, f"Analyst cost of false alarms per 10,000 alerts, at {TARGET:.0%} recall",
             fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.01, "Rough estimate: €6 (Baltic/Polish hub, solid) to €12 (Western Europe, light) per false alarm, "
             "95% of alerts false. Sources: docs/decisions.md.", fontsize=9.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(OUT / "poster-3-cost.png")
    plt.close(fig)


def main() -> int:
    path = C.DATA_PROCESSED / "final_results_test.csv"
    if not path.exists():
        print(f"missing {path}: run make evaluate first")
        return 1
    res = pd.read_csv(path)
    OUT.mkdir(parents=True, exist_ok=True)
    fig_false_alarms(res)
    fig_cost(res)
    fig_price_of_safety(curve_points(res))
    print("wrote poster-1-false-alarms.png, poster-2-price-of-safety.png, poster-3-cost.png in reports/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
