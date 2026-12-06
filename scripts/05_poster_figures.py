"""Step 5: figures for the README and the poster, from the final test run.

    python scripts/05_poster_figures.py

Reads  data/processed/final_results_test.csv (written by scripts/04_evaluate.py)
       and re-scores test with the frozen pipeline (same code, same seed; the
       script checks that its numbers equal the saved results, so nothing new
       is chosen on test).

Writes reports/03-final-model-details.md (the numbers behind figures 6-7 and the
false-alarm rate by birth-date availability) and two versions of every figure:
  reports/figures/poster-N-*.png         README version: white background,
                                         title, subtitle and footnote inside the image
  reports/figures/poster/poster-N-*.svg  poster version (A0): vector, transparent
                                         background, light text for the dark layout,
                                         large fonts, short one-line labels, no title
                                         or footnote (they live in the layout)

  1 false-alarms     final model vs baselines at 99% recall
  2 price-of-safety  false alarms along the recall axis, baseline vs final
  3 cost             analyst cost per 10,000 alerts
  4 all-models       all models x all recall targets, 95% intervals
  5 features         what the record and frequency features add
  6 error-types      types of the final model's false alarms on test
  7 shap             which features drive the final model, on test

Figures 6 and 7 describe the frozen final model on the test pairs (trained on
train, threshold for 99% recall chosen on validation). They are descriptive
only; nothing is chosen from them (docs/decisions.md, 2026-12-04).

Cost assumptions (docs/decisions.md, 2026-11-29): 9,500 non-matches per
10,000 alerts; €6 (hub) and €12 (Western Europe) per false alarm.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import font_manager
import numpy as np
import pandas as pd

from screening import config as C
from screening import evaluate as ev
from screening.lists import values

FIG_DIR = ROOT / "reports" / "figures"
# Lato Semibold / Bold (SIL OFL, assets/fonts/OFL.txt) for the poster: DejaVu Sans has no semibold weight
for _f in (ROOT / "assets" / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(_f))
# Canva rasterises an uploaded SVG at its nominal size (720 pt -> 960 px). The poster SVGs therefore
# declare a 6x larger size (same drawing, scaled viewBox), so Canva renders them at ~5,800 px wide:
# about 300 dpi for a 45 cm wide figure on A0.
SVG_SIZE_FACTOR = 6
TARGET = 0.99
NON_MATCHES = 9_500                       # per 10,000 alerts (95% false alerts)
COST = {"hub": 6, "west": 12}             # € per false alarm

# Two themes. Older approaches in blues (light = simpler), the final model as the accent.
THEMES = {
    "repo": {
        "out": FIG_DIR, "transparent": False, "headings": True, "ext": ".png", "scale": 1.0,
        "font": "DejaVu Sans", "weight": "normal",
        "short": False, "shap_top": 12, "price_x": (93.6, 100.2, [94, 95, 96, 97, 98, 99, 100]),
        "cost_room": 1.32,
        "ink": "#191919", "ink_2": "#666666", "grid": "#e3e3e3", "edge": "white",
        "colour": {"review_all": "#b8c4d2", "baseline": "#7fa9de", "logreg": "#4f8ad3",
                   "lgbm_name": "#2f6fc0", "lgbm_no_freq": "#8fa7c4", "lgbm_full": "#c2378f"},
        "ident": "#1f4e8c", "other": "#8fb5e6", "name_feat": "#2f6fc0", "record_feat": "#00977a",
    },
    "poster": {   # for the dark navy poster layout; cyan accent as in the layout
        "out": FIG_DIR / "poster", "transparent": True, "headings": False, "ext": ".svg", "scale": 1.54,
        "font": "Lato", "weight": "semibold",   # semibold: readable from 2 m
        "short": True, "shap_top": 8, "price_x": (94.7, 100.25, [95, 96, 97, 98, 99, 100]),
        "cost_room": 1.6,
        "ink": "#eef3fa", "ink_2": "#aebdd3", "grid": "#34466a", "edge": "#16223d",
        "colour": {"review_all": "#5d6f8c", "baseline": "#6f9fe0", "logreg": "#4f8ad3",
                   "lgbm_name": "#3a74c9", "lgbm_no_freq": "#7f95b5", "lgbm_full": "#4fd6e3"},
        "ident": "#4fd6e3", "other": "#5b8fd6", "name_feat": "#5b8fd6", "record_feat": "#4fd6e3",
    },
}
T = THEMES["repo"]                        # the active theme, set in main()

LABEL = {"review_all": "Review every alert", "baseline": "Name similarity only (no ML)",
         "logreg": "Logistic regression", "lgbm_name": "LightGBM, names only",
         "lgbm_no_freq": "LightGBM, names + record,\nno name-frequency features",
         "lgbm_full": "LightGBM, names + record (final)"}
# poster: one line each, so the bars get the space (A0, read from 2 m)
LABEL_SHORT = {"review_all": "Review every alert", "baseline": "Name similarity (no ML)",
               "logreg": "Logistic regression", "lgbm_name": "LightGBM, names only",
               "lgbm_no_freq": "LightGBM, no name frequency", "lgbm_full": "LightGBM, final"}


def lab(m):
    return LABEL_SHORT[m] if T["short"] else LABEL[m]


def fs(x):
    """Font size (and marker size, label offset) in the active theme: the poster is 1.54x larger
    (base 20 pt instead of 13)."""
    return x * T["scale"]


def use_theme(name):
    global T
    T = THEMES[name]
    plt.rcdefaults()
    plt.rcParams.update({"font.family": T["font"], "font.weight": T["weight"], "axes.labelweight": T["weight"],
                         "font.size": fs(13), "svg.fonttype": "path", "svg.hashsalt": "sanctions-screening", "axes.edgecolor": T["grid"],
                         "axes.labelcolor": T["ink_2"], "xtick.color": T["ink_2"], "ytick.color": T["ink"],
                         "text.color": T["ink"], "savefig.transparent": T["transparent"],
                         "savefig.facecolor": "none" if T["transparent"] else "white",
                         "figure.facecolor": "none" if T["transparent"] else "white",
                         "axes.facecolor": "none" if T["transparent"] else "white",
                         "savefig.dpi": 300})
    T["out"].mkdir(parents=True, exist_ok=True)


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def finish(fig, name, title=None, subtitle=None, footnote=None, top=0.84, bottom=0.04):
    """Headings and footnote only in the README version; the poster has them in its layout."""
    if T["headings"]:
        if title:
            fig.text(0.01, 0.97, title, fontsize=17, fontweight="bold", color=T["ink"], va="top")
        if subtitle:
            fig.text(0.01, 0.90, subtitle, fontsize=13, color=T["ink_2"], va="top")
        if footnote:
            fig.text(0.01, 0.01, footnote, fontsize=10, color=T["ink_2"])
        fig.tight_layout(rect=(0, bottom, 1, top))
    else:
        fig.tight_layout()
    path = T["out"] / (Path(name).stem + T["ext"])
    fig.savefig(path, metadata={"Date": None} if T["ext"] == ".svg" else None)
    if T["ext"] == ".svg":   # declare a larger nominal size (see SVG_SIZE_FACTOR); the drawing is unchanged
        svg = path.read_text()
        head = re.search(r'<svg [^>]*>', svg).group(0)
        new = re.sub(r'(width|height)="([\d.]+)pt"',
                     lambda m: f'{m.group(1)}="{float(m.group(2)) * SVG_SIZE_FACTOR:g}pt"', head)
        path.write_text(svg.replace(head, new, 1))
    plt.close(fig)


def fig_false_alarms(res):
    r = res[res["target_recall"] == TARGET].set_index("model")
    order = ["review_all", "baseline", "logreg", "lgbm_name", "lgbm_full"]
    vals = [1.0] + [r.loc[m, "fa_rate"] for m in order[1:]]
    fig, ax = plt.subplots(figsize=(10, 4.6 if T["headings"] else 3.8))
    y = np.arange(len(order))[::-1]
    ax.barh(y, [100 * v for v in vals], height=0.6, color=[T["colour"][m] for m in order])
    for yi, v, m in zip(y, vals, order):
        ax.text(100 * v + 1.2, yi, f"{100 * v:.1f}%" if v < 1 else "100%", va="center",
                fontsize=fs(16) if m == "lgbm_full" else fs(13), fontweight="bold" if m == "lgbm_full" else T["weight"],
                color=T["colour"]["lgbm_full"] if (T["short"] and m == "lgbm_full") else T["ink"])
    ax.set_yticks(y, [lab(m) for m in order])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    if T["short"]:   # poster: the final model's label in its accent colour
        ax.get_yticklabels()[-1].set_color(T["colour"]["lgbm_full"])
    ax.set_xlim(0, 112)
    ax.set_xticks([])
    style(ax)
    ax.spines["bottom"].set_visible(False)
    times = r.loc["baseline", "fa_rate"] / r.loc["lgbm_full", "fa_rate"]
    finish(fig, "poster-1-false-alarms.png",
           f"{times:.1f}× fewer false alarms than name similarity alone",
           f"Share of non-matching pairs that still reach an analyst, at {TARGET:.0%} recall",
           "Test set: 53,021 pairs, 6,467 non-matching. Thresholds chosen on validation pairs.")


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


MARKED = (0.95, 0.99, 0.995, 0.999)
# (model, target recall) -> label offset in points and alignment; chosen so no label touches a line
LABEL_OFFSET = {("baseline", 0.95): (0, 16, "center"), ("baseline", 0.99): (-12, 4, "right"),
                ("baseline", 0.995): (-12, 2, "right"),
                ("lgbm_full", 0.95): (0, -16, "center"), ("lgbm_full", 0.99): (0, -18, "center"),
                ("lgbm_full", 0.995): (10, -14, "left"), ("lgbm_full", 0.999): (-12, 0, "right")}


# Poster: only the marked targets, joined by straight segments (as in the poster mock-up);
# baseline labels in text colour, final model labels in its accent colour.
MARKED_POSTER = (0.95, 0.98, 0.99, 0.995, 0.999)
POSTER_OFFSET = {("baseline", 0.95): (0, 16, "center"), ("baseline", 0.98): (-6, 16, "right"),
                 ("baseline", 0.99): (-12, 4, "right"), ("baseline", 0.995): (0, 16, "center"),
                 ("lgbm_full", 0.95): (0, 16, "center"), ("lgbm_full", 0.98): (0, 16, "center"),
                 ("lgbm_full", 0.99): (-8, 14, "right"), ("lgbm_full", 0.995): (12, -16, "left"),
                 ("lgbm_full", 0.999): (-12, 4, "right")}


def fig_price_of_safety(pts):
    fig, ax = plt.subplots(figsize=(10, 5.2 if T["headings"] else 4.6))
    marked, offsets = (MARKED_POSTER, POSTER_OFFSET) if T["short"] else (MARKED, LABEL_OFFSET)
    for m in ("baseline", "lgbm_full"):
        g = pts[pts["model"] == m].sort_values("target_recall")
        if T["short"]:
            g = g[np.isclose(g["target_recall"].to_numpy()[:, None], marked).any(axis=1)]
        g = g[100 * g["recall_reached"] >= T["price_x"][0]]
        name = "LightGBM (final)" if (T["short"] and m == "lgbm_full") else lab(m)
        ax.plot(100 * g["recall_reached"], 100 * g["fa_rate"], color=T["colour"][m], lw=fs(2.5), label=name)
        for r in marked:
            p = g[np.isclose(g["target_recall"], r)].iloc[0]
            if T["short"]:   # every marked target gets a point; labels only where an offset is set
                ax.plot(100 * p["recall_reached"], 100 * p["fa_rate"], "o", ms=fs(8), color=T["colour"][m],
                        mec=T["edge"], mew=2, zorder=3)
            if (m, r) not in offsets:
                continue
            if not T["short"]:
                ax.plot(100 * p["recall_reached"], 100 * p["fa_rate"], "o", ms=fs(9), color=T["colour"][m],
                        mec=T["edge"], mew=2, zorder=3)
            dx, dy, ha = offsets[(m, r)]
            accent = T["short"] and m == "lgbm_full"
            ax.annotate(f"{100 * p['fa_rate']:.1f}%", (100 * p["recall_reached"], 100 * p["fa_rate"]),
                        textcoords="offset points", xytext=(fs(dx), fs(dy)), ha=ha, va="center", fontsize=fs(12),
                        color=T["colour"][m] if accent else T["ink"],
                        fontweight="bold" if m == "lgbm_full" else T["weight"])
    ax.set_yscale("log")
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_yticks(ticks, [f"{t}%" for t in ticks])
    ax.set_ylim(1, 100)
    ax.minorticks_off()
    lo, hi, xt = T["price_x"]   # README from 93.6% (below that the final model drops under 1%); poster from 95%
    ax.set_xlim(lo, hi)
    ax.set_xticks(xt, [f"{x}%" for x in xt])
    ax.grid(axis="y", color=T["grid"], lw=1)
    ax.set_xlabel("Recall: share of true matches found")
    ax.set_ylabel("False alarms (log scale)" if T["short"] else "False alarms, % of non-matches\n(log scale, starts at 1%)")
    style(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=fs(12), labelcolor=T["ink"])
    finish(fig, "poster-2-price-of-safety.png", "The price of safety",
           "Every extra point of recall costs more false alarms; without ML the cost explodes",
           "Test set. Marked: 95%, 99%, 99.5% (and 99.9% for the final model) recall targets (thresholds from validation pairs). "
           "Log scale.", top=0.86)


def fig_cost(res):
    r = res[res["target_recall"] == TARGET].set_index("model")
    order = ["review_all", "baseline", "lgbm_full"]
    fa = {"review_all": 1.0, "baseline": r.loc["baseline", "fa_rate"], "lgbm_full": r.loc["lgbm_full", "fa_rate"]}
    hub = {m: NON_MATCHES * fa[m] * COST["hub"] for m in order}
    west = {m: NON_MATCHES * fa[m] * COST["west"] for m in order}
    fig, ax = plt.subplots(figsize=(10, 3.8 if T["headings"] else 3.0))
    y = np.arange(len(order))[::-1]
    for yi, m in zip(y, order):
        ax.barh(yi, hub[m] / 1000, height=0.55, color=T["colour"][m])
        ax.barh(yi, (west[m] - hub[m]) / 1000, left=hub[m] / 1000, height=0.55, color=T["colour"][m], alpha=0.4)
        ax.text(west[m] / 1000 + 1.5, yi, f"€{hub[m] / 1000:,.1f}k – €{west[m] / 1000:,.1f}k", va="center",
                fontsize=fs(15) if m == "lgbm_full" else fs(13), fontweight="bold" if m == "lgbm_full" else T["weight"],
                color=T["colour"]["lgbm_full"] if (T["short"] and m == "lgbm_full") else T["ink"])
    ax.set_yticks(y, [lab(m) for m in order])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    if T["short"]:   # poster: the final model's label in its accent colour
        ax.get_yticklabels()[-1].set_color(T["colour"]["lgbm_full"])
    ax.set_xlim(0, max(west.values()) / 1000 * T["cost_room"])
    ax.set_xticks([])
    style(ax)
    ax.spines["bottom"].set_visible(False)
    finish(fig, "poster-3-cost.png",
           f"Analyst cost of false alarms per 10,000 alerts, at {TARGET:.0%} recall", None,
           "Rough estimate: €6 (Baltic/Polish hub, solid) to €12 (Western Europe, light) per false alarm, "
           "95% of alerts false. Sources: README.", top=0.9, bottom=0.05)


RECALL_ORDER = [0.95, 0.98, 0.99, 0.995]
MODELS_ALL = ["baseline", "logreg", "lgbm_name", "lgbm_no_freq", "lgbm_full"]


def _ci(g, m):
    return [100 * float(x) for x in str(g.loc[m, "fa_rate_ci"]).strip("()").split(",")]


def fig_all_models(res):
    """Small multiples: one panel per recall target, false alarms with 95% bootstrap interval."""
    # poster version: wider and taller for the 1.54x fonts (not on the poster, kept for completeness)
    fig, axes = plt.subplots(1, 4, figsize=(15, 5) if T["headings"] else (23, 6.5), sharey=True)
    y = np.arange(len(MODELS_ALL))[::-1]
    for ax, r in zip(axes, RECALL_ORDER):
        g = res[np.isclose(res["target_recall"], r)].set_index("model")
        for yi, m in zip(y, MODELS_ALL):
            v = 100 * g.loc[m, "fa_rate"]
            lo, hi = _ci(g, m)
            ax.plot([lo, hi], [yi, yi], color=T["colour"][m], lw=2.5, solid_capstyle="round")
            ax.plot(v, yi, "o", ms=fs(10), color=T["colour"][m], mec=T["edge"], mew=1.5, zorder=3)
            ax.text(hi * 1.15, yi, f"{v:.1f}%", va="center", fontsize=fs(11), color=T["ink"],
                    fontweight="bold" if m == "lgbm_full" else T["weight"])
        ax.set_xscale("log")
        ticks = [1, 3, 10, 30, 100]
        ax.set_xticks(ticks, [f"{x}%" for x in ticks])
        ax.minorticks_off()
        ax.set_xlim(0.8, 400)
        ax.grid(axis="x", color=T["grid"], lw=1)
        ax.set_title(f"{r:.1%} recall".replace(".0%", "%"), fontsize=fs(13), color=T["ink"])
        style(ax)
    axes[0].set_yticks(y, [lab(m) for m in MODELS_ALL])
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    finish(fig, "poster-4-all-models.png", "All models at every recall target",
           "False alarms (% of non-matching pairs) on the test set; line = 95% bootstrap interval "
           "over entity groups",
           "Thresholds chosen on validation pairs, evaluated once on 53,021 test pairs "
           "(6,467 non-matching). Log scale.", top=0.86)


def fig_features(res):
    """What each feature group adds, at 99% recall, with intervals."""
    g = res[np.isclose(res["target_recall"], TARGET)].set_index("model")
    steps = [("lgbm_name", "Names only"), ("lgbm_full", "Names + record fields\n(birth date, country, ID, address)"),
             ("lgbm_no_freq", "Names + record fields,\nwithout name frequency")]
    fig, ax = plt.subplots(figsize=(10, 4.2 if T["headings"] else 3.4))
    y = np.arange(len(steps))[::-1]
    for yi, (m, lab) in zip(y, steps):
        v = 100 * g.loc[m, "fa_rate"]
        lo, hi = _ci(g, m)
        ax.barh(yi, v, height=0.55, color=T["colour"][m])
        ax.plot([lo, hi], [yi, yi], color=T["ink"], lw=1.5)
        ax.plot([lo, lo], [yi - 0.1, yi + 0.1], color=T["ink"], lw=1.5)
        ax.plot([hi, hi], [yi - 0.1, yi + 0.1], color=T["ink"], lw=1.5)
        ax.text(hi + 0.15, yi, f"{v:.1f}%", va="center", fontsize=fs(15) if m == "lgbm_full" else fs(13),
                fontweight="bold" if m == "lgbm_full" else T["weight"], color=T["ink"])
    ax.set_yticks(y, [s[1] for s in steps])
    ax.get_yticklabels()[1].set_fontweight("bold")
    ax.set_xlim(0, 6.2)
    ax.set_xticks([])
    style(ax)
    ax.spines["bottom"].set_visible(False)
    finish(fig, "poster-5-features.png", "What the features add",
           f"LightGBM, false alarms at {TARGET:.0%} recall on the test set (line: 95% interval)",
           "Name frequency = how many listed entities share a name. It carries a known residual leak\n"
           "(docs/decisions.md), so the true gain of the frequency features lies between the two bars.",
           bottom=0.09)


_ID = re.compile(r"[^a-z0-9]")
def _status(r, props, kind="plain"):
    """same / different / missing for one record field, from the raw values (as in notebook 09)."""
    norm = (lambda v: _ID.sub("", str(v).lower())) if kind == "id" else (lambda v: str(v).strip().lower())
    L = {norm(v) for v in values(r, "left", props)} - {""}
    R = {norm(v) for v in values(r, "right", props)} - {""}
    if kind == "id":
        L, R = {x for x in L if len(x) >= 4}, {x for x in R if len(x) >= 4}
    if not L or not R:
        return "missing"
    if L & R or (kind == "dob" and any(a.startswith(b) or b.startswith(a) for a in L for b in R)):
        return "same"
    return "different"


def _fa_type(d):
    """One type per false alarm, first rule that matches (same rules as notebook 09, section 3)."""
    ident = d["n_exact_name"] == 1
    same_rec = (d["dob"] == "same") | (d["idnum"] == "same")
    diff_rec = (d["dob"] == "different") | (d["idnum"] == "different") | (d["country"] == "different")
    person = d["left_schema"] == "Person"
    rules = [("Identical name, label doubtful", ident & same_rec),
             ("Identical name, record fields differ", ident & diff_rec),
             ("Identical name, nothing else to compare", ident),
             ("Company: same name, other legal form", ~person & (d["n_sim_core"] >= 0.95)
              & d["n_legal_form"].isin(["conflict", "one_side"])),
             ("Different script", d["n_script"] == "different"),
             ("Near-identical spelling", d["n_sim_sort"] >= 0.9),
             ("One name contained in the other", d["n_token_coverage"] == 1),
             ("Common name", (d["n_freq_name_band"] >= 2) | (d["n_freq_word_band"] >= 3))]
    out = pd.Series("Other", index=d.index)
    for name, rule in reversed(rules):
        out[rule.fillna(False).to_numpy()] = name
    return out


def final_model_errors(res):
    """The frozen final model on test: trained on train, threshold for 99% recall chosen on val.
    Returns its false alarms on test with a type each, the test non-matches with a false-alarm flag
    and the record-field status, and SHAP on test. Descriptive only: nothing is chosen from these numbers."""
    df, _ = ev.load_pairs()
    train, val, test = df[df["split"] == "train"], df[df["split"] == "val"], df[df["split"] == "test"].copy()
    cols = ev.feature_columns(df)["lgbm_full"]
    model = ev.make_model("lgbm_full", train[cols]).fit(train[cols], train["y"])
    t = ev.threshold_for_recall(val["y"], model.predict_proba(val[cols])[:, 1], TARGET)
    test["score"] = model.predict_proba(test[cols])[:, 1]
    neg = test[test["y"] == 0].copy()
    neg["false_alarm"] = neg["score"] >= t
    # must be the same false alarms as in the saved final results
    saved = res[(res["model"] == "lgbm_full") & np.isclose(res["target_recall"], TARGET)]["false_alarms"].iloc[0]
    assert neg["false_alarm"].sum() == saved, f"{neg['false_alarm'].sum()} false alarms != saved {saved}"
    raw = pd.read_parquet(C.PAIRS_SPLIT, columns=["pair_id"] + [f"{s}_{p}" for s in ("left", "right")
                          for p in ("birthDate", "country", "nationality", "idNumber")])
    raw = raw[raw["pair_id"].isin(neg["pair_id"])].set_index("pair_id")
    st = pd.DataFrame({"dob": [_status(r, ["birthDate"], "dob") for r in raw.itertuples(index=False)],
                       "country": [_status(r, ["country", "nationality"]) for r in raw.itertuples(index=False)],
                       "idnum": [_status(r, ["idNumber"], "id") for r in raw.itertuples(index=False)]}, index=raw.index)
    neg = neg.join(st, on="pair_id")
    fa = neg[neg["false_alarm"]].copy()
    fa["type"] = _fa_type(fa)
    contrib = model.booster_.predict(test[cols], pred_contrib=True)[:, :-1]
    shap = pd.Series(np.abs(contrib).mean(axis=0), index=cols).sort_values(ascending=False)
    return fa, neg, shap


def write_numbers(fa, neg, shap):
    """reports/03-final-model-details.md: every number of figures 6-7 and the birth-date split, so the
    README and the poster can cite a file for each of them."""
    both = neg["dob"] != "missing"
    by_dob = pd.DataFrame({
        "group": ["Both birth dates known", "At least one birth date missing", "All non-matching test pairs"],
        "non_matches": [int(both.sum()), int((~both).sum()), len(neg)],
        "false_alarms": [int(neg.loc[both, "false_alarm"].sum()), int(neg.loc[~both, "false_alarm"].sum()),
                         int(neg["false_alarm"].sum())]})
    by_dob["fa_rate"] = by_dob["false_alarms"] / by_dob["non_matches"]
    types = fa["type"].value_counts()
    ident = types[types.index.str.startswith("Identical name")].sum()
    share = shap / shap.sum()
    lines = ["# Final model on the test pairs: error types, SHAP, birth dates", "",
             "Written by `scripts/05_poster_figures.py`. Frozen final model (LightGBM, names + record),",
             "trained on train, threshold for 99% recall chosen on validation, applied once to the test pairs.",
             "Descriptive only: nothing is chosen from these numbers (docs/decisions.md, 2026-12-04).", "",
             "## False alarms by birth-date availability", "",
             "| Group | Non-matching pairs | False alarms | False-alarm rate |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {r.group} | {r.non_matches:,} | {r.false_alarms:,} | {r.fa_rate:.2%} |" for r in by_dob.itertuples()]
    lines += ["", "\"Known\" = at least one birth date recorded on each side (raw values, as in notebook 09).", "",
              "## Types of the false alarms (figure 6)", "",
              f"{len(fa)} false alarms; identical name or alias: {ident} ({ident / len(fa):.1%}).", "",
              "| Type | False alarms | Share |", "| --- | ---: | ---: |"]
    lines += [f"| {k} | {n} | {n / len(fa):.1%} |" for k, n in types.items()]
    lines += ["", "## What drives the model (figure 7)", "",
              "| Rank | Feature | Mean absolute SHAP (log-odds) | Share |", "| ---: | --- | ---: | ---: |"]
    lines += [f"| {i} | {FEATURE_NAME.get(k, k)} (`{k}`) | {shap[k]:.3f} | {share[k]:.1%} |"
              for i, k in enumerate(shap.index, 1)]
    (ROOT / "reports" / "03-final-model-details.md").write_text("\n".join(lines) + "\n")
    return by_dob


TYPE_SHORT = {"Identical name, nothing else to compare": "Same name, nothing to compare",
              "Identical name, record fields differ": "Same name, record fields differ",
              "Identical name, label doubtful": "Same name, label doubtful",
              "Company: same name, other legal form": "Company, other legal form",
              "One name contained in the other": "One name inside the other"}


def fig_error_types(fa, n_neg):
    counts = fa["type"].value_counts()
    is_ident = counts.index.str.startswith("Identical name")
    order = pd.concat([counts[is_ident], counts[~is_ident]])   # identical-name types first, as one group
    share = order / order.sum()
    in_group = order.index.str.startswith("Identical name")
    n_ident = int(in_group.sum())
    fig, ax = plt.subplots(figsize=(10, 5.2 if T["headings"] else 4.6))
    y = np.arange(len(order))[::-1]
    ax.barh(y, 100 * share.values, height=0.6, color=[T["ident"] if g else T["other"] for g in in_group])
    for yi, (k, n) in zip(y, order.items()):
        ax.text(100 * share[k] + 0.8, yi, (f"{100 * share[k]:.0f}% ({n})" if T["short"] else f"{100 * share[k]:.0f}%  ({n})"), va="center", fontsize=fs(12), color=T["ink"])
    # bracket that adds up the identical-name group, so the headline number is visible on the chart
    top, bottom = y[0], y[n_ident - 1]
    xb = 100 * share.max() * (1.52 if T["short"] else 1.36)   # poster: right of the larger value labels
    ax.plot([xb - 1, xb, xb, xb - 1], [top + 0.3, top + 0.3, bottom - 0.3, bottom - 0.3], color=T["ink"], lw=1.2)
    total = f"{share[in_group].sum():.0%} together\n({order[in_group].sum()} of {order.sum()})"
    if T["short"]:   # poster: under the bracket, in the empty area right of the short bars
        mid = (top + bottom) / 2
        ax.plot([xb, xb - 14], [mid, bottom - 1.0], color=T["ink"], lw=1.2)   # leader from the bracket to the total
        ax.text(xb - 14, bottom - 1.1, total, ha="center", va="top", fontsize=fs(12), fontweight="bold", color=T["ident"])
    else:
        ax.text(xb + 1, (top + bottom) / 2, total, va="center", fontsize=fs(12), fontweight="bold", color=T["ident"])
    ax.set_yticks(y, [TYPE_SHORT.get(k, k) for k in order.index] if T["short"] else order.index)
    ax.set_xlim(0, 100 * share.max() * (1.6 if T["short"] else 1.75))
    ax.set_xticks([])
    style(ax)
    ax.spines["bottom"].set_visible(False)
    finish(fig, "poster-6-error-types.png",
           f"{share[in_group].sum():.0%} of the remaining false alarms share an identical name",
           f"Final model at {TARGET:.0%} recall: {len(fa)} false alarms among {n_neg:,} non-matching test pairs",
           "Test set, threshold chosen on validation pairs. Rules: notebook 09, section 3.", top=0.85)


FEATURE_NAME = {
    "n_sim_sort": "Name similarity (word order ignored)", "n_sim_set": "Name similarity (shared words)",
    "n_jaro_winkler": "Name similarity (Jaro-Winkler)", "n_exact_name": "Identical name or alias",
    "n_token_coverage": "Share of words covered", "n_phonetic_match": "Names sound alike",
    "n_sim_core": "Company name without legal form", "n_freq_word_band": "How common the rarest shared word is",
    "n_freq_name_band": "How common the full name is", "n_initials": "Initials compatible",
    "n_lastname_status": "Last name", "n_firstname_status": "First name", "n_numbers": "Numbers in the name",
    "n_script": "Same or different script", "n_legal_form": "Legal form", "r_dob_status": "Birth date",
    "r_country_status": "Country / nationality", "r_id_status": "ID number", "r_address_sim": "Address similarity",
    "is_person": "Person or company"}


def fig_shap(shap):
    top = T["shap_top"]   # README 12, poster 8 (the rest add 3% or less each)
    share = 100 * shap / shap.sum()
    s = share.head(top)
    fig, ax = plt.subplots(figsize=(10, 5.6 if T["headings"] else 5.0))
    y = np.arange(len(s))[::-1]
    cols = [T["name_feat"] if k.startswith("n_") else T["record_feat"] if k.startswith("r_") else T["colour"]["review_all"]
            for k in s.index]
    ax.barh(y, s.values, height=0.6, color=cols)
    for yi, v in zip(y, s.values):
        ax.text(v + s.max() * 0.01, yi, f"{v:.0f}%", va="center", fontsize=fs(11), color=T["ink"])
    names = {**FEATURE_NAME, "n_freq_word_band": "How common the rarest word is"} if T["short"] else FEATURE_NAME
    ax.set_yticks(y, [names.get(k, k) for k in s.index])
    ax.set_xticks([])
    ax.set_xlim(0, s.max() * 1.12)
    style(ax)
    ax.spines["bottom"].set_visible(False)
    if T["headings"]:   # poster: the colour key is a note under the figure in the layout
        ax.legend(handles=[Patch(color=T["name_feat"], label="name feature"),
                           Patch(color=T["record_feat"], label="record field")],
                  frameon=False, loc="lower right", fontsize=fs(12), labelcolor=T["ink"])
    rest = share.iloc[top:]
    finish(fig, "poster-7-shap.png", "What drives the final model",
           f"Share of the total mean absolute SHAP value on the test pairs, top {top} of {len(shap)} features",
           f"Not shown: the remaining {len(rest)} features each add {rest.max():.0f}% or less; \"identical name\" "
           "adds 0 because the similarity scores already contain it.", top=0.86, bottom=0.05)


def main() -> int:
    path = C.DATA_PROCESSED / "final_results_test.csv"
    if not path.exists():
        print(f"missing {path}: run make evaluate first")
        return 1
    res = pd.read_csv(path)
    pts = curve_points(res)
    fa, neg, shap = final_model_errors(res)
    n_neg = len(neg)
    for theme in ("repo", "poster"):
        use_theme(theme)
        fig_false_alarms(res)
        fig_cost(res)
        fig_price_of_safety(pts)
        fig_all_models(res)
        fig_features(res)
        fig_error_types(fa, n_neg)
        fig_shap(shap)
    print(write_numbers(fa, neg, shap).to_string())
    print(fa["type"].value_counts().to_string())
    print((100 * shap / shap.sum()).round(1).to_string())
    print(shap.round(3).to_string())
    print("wrote poster-1 ... poster-7 in reports/figures/ and reports/figures/poster/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
