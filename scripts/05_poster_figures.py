"""Step 5: figures for the poster and the README, from the final test run.

    python scripts/05_poster_figures.py

Reads  data/processed/final_results_test.csv (written by scripts/04_evaluate.py)
       and, for the cost curve, re-scores test with the frozen pipeline
       (same code, same seed; the script checks that its numbers equal the
       saved results, so nothing new is chosen on test).
Writes reports/figures/poster-1-false-alarms.png       final model vs baselines at 99% recall
       reports/figures/poster-2-price-of-safety.png     cost curve, baseline vs final
       reports/figures/poster-3-cost.png                analyst cost per 10,000 alerts
       reports/figures/poster-4-all-models.png          all models x all recall targets, 95% intervals
       reports/figures/poster-5-features.png            what the record and frequency features add
       reports/figures/poster-6-error-types.png         types of the remaining false alarms (val)
       reports/figures/poster-7-shap.png                which features drive the final model (val)

Figures 6 and 7 use the validation pairs, not test (error analysis on val,
docs/decisions.md 2026-11-16): model trained on train, threshold for 99%
recall chosen on val.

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
import re

from screening import config as C
from screening import evaluate as ev
from screening.lists import values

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
                     "savefig.transparent": False, "savefig.facecolor": "white", "figure.facecolor": "white",
                     "savefig.dpi": 300})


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


RECALL_ORDER = [0.95, 0.98, 0.99, 0.995]
MODELS_ALL = ["baseline", "logreg", "lgbm_name", "lgbm_no_freq", "lgbm_full"]
COLOUR["lgbm_no_freq"] = "#8fa7c4"
LABEL["lgbm_no_freq"] = "LightGBM, names + record,\nno name-frequency features"


def fig_all_models(res):
    """Small multiples: one panel per recall target, false alarms with 95% bootstrap interval."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
    y = np.arange(len(MODELS_ALL))[::-1]
    for ax, r in zip(axes, RECALL_ORDER):
        g = res[np.isclose(res["target_recall"], r)].set_index("model")
        for yi, m in zip(y, MODELS_ALL):
            v = 100 * g.loc[m, "fa_rate"]
            lo, hi = (100 * float(x) for x in str(g.loc[m, "fa_rate_ci"]).strip("()").split(","))
            ax.plot([lo, hi], [yi, yi], color=COLOUR[m], lw=2.5, solid_capstyle="round")
            ax.plot(v, yi, "o", ms=10, color=COLOUR[m], mec="white", mew=1.5, zorder=3)
            ax.text(hi * 1.15, yi, f"{v:.1f}%", va="center", fontsize=11, color=INK,
                    fontweight="bold" if m == "lgbm_full" else "normal")
        ax.set_xscale("log")
        ticks = [1, 3, 10, 30, 100]
        ax.set_xticks(ticks, [f"{x}%" for x in ticks])
        ax.minorticks_off()
        ax.set_xlim(0.8, 400)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_title(f"{r:.1%} recall".replace(".0%", "%"), fontsize=13, color=INK)
        style(ax)
    axes[0].set_yticks(y, [LABEL[m] for m in MODELS_ALL])
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.text(0.01, 0.97, "All models at every recall target", fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.905, "False alarms (% of non-matching pairs) on the test set; line = 95% bootstrap interval "
             "over entity groups", fontsize=13, color=INK_2, va="top")
    fig.text(0.01, 0.01, "Thresholds chosen on validation pairs, evaluated once on 53,021 test pairs "
             "(6,467 non-matching). Log scale.", fontsize=10, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    fig.savefig(OUT / "poster-4-all-models.png")
    plt.close(fig)


def fig_features(res):
    """What each feature group adds, at 99% recall, with intervals."""
    g = res[np.isclose(res["target_recall"], TARGET)].set_index("model")
    steps = [("lgbm_name", "Names only"), ("lgbm_full", "Names + record fields\n(birth date, country, ID, address)"),
             ("lgbm_no_freq", "Names + record fields,\nwithout name frequency")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    y = np.arange(len(steps))[::-1]
    for yi, (m, lab) in zip(y, steps):
        v = 100 * g.loc[m, "fa_rate"]
        lo, hi = (100 * float(x) for x in str(g.loc[m, "fa_rate_ci"]).strip("()").split(","))
        ax.barh(yi, v, height=0.55, color=COLOUR[m])
        ax.plot([lo, hi], [yi, yi], color=INK, lw=1.5)
        ax.plot([lo, lo], [yi - 0.1, yi + 0.1], color=INK, lw=1.5)
        ax.plot([hi, hi], [yi - 0.1, yi + 0.1], color=INK, lw=1.5)
        ax.text(hi + 0.15, yi, f"{v:.1f}%", va="center", fontsize=15 if m == "lgbm_full" else 13,
                fontweight="bold" if m == "lgbm_full" else "normal", color=INK)
    ax.set_yticks(y, [s[1] for s in steps])
    ax.get_yticklabels()[1].set_fontweight("bold")
    ax.set_xlim(0, 6.2)
    ax.set_xticks([])
    style(ax)
    ax.spines["bottom"].set_visible(False)
    fig.text(0.01, 0.97, "What the features add", fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.89, f"LightGBM, false alarms at {TARGET:.0%} recall on the test set (black line: 95% interval)",
             fontsize=13, color=INK_2, va="top")
    fig.text(0.01, 0.01, "Name frequency = how many listed entities share a name. It carries a known residual leak\n"
             "(docs/decisions.md), so the true gain of the frequency features lies between the two bars.",
             fontsize=10, color=INK_2)
    fig.tight_layout(rect=(0, 0.09, 1, 0.84))
    fig.savefig(OUT / "poster-5-features.png")
    plt.close(fig)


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


def val_errors():
    """Final model trained on train, threshold for 99% recall on val; its false alarms and SHAP on val."""
    df, _ = ev.load_pairs()
    train, val = df[df["split"] == "train"], df[df["split"] == "val"].copy()
    cols = ev.feature_columns(df)["lgbm_full"]
    model = ev.make_model("lgbm_full", train[cols]).fit(train[cols], train["y"])
    val["score"] = model.predict_proba(val[cols])[:, 1]
    t = ev.threshold_for_recall(val["y"], val["score"], TARGET)
    fa = val[(val["score"] >= t) & (val["y"] == 0)].copy()
    raw = pd.read_parquet(C.PAIRS_SPLIT, columns=["pair_id"] + [f"{s}_{p}" for s in ("left", "right")
                          for p in ("birthDate", "country", "nationality", "idNumber")])
    raw = raw[raw["pair_id"].isin(fa["pair_id"])].set_index("pair_id")
    st = pd.DataFrame({"dob": [_status(r, ["birthDate"], "dob") for r in raw.itertuples(index=False)],
                       "country": [_status(r, ["country", "nationality"]) for r in raw.itertuples(index=False)],
                       "idnum": [_status(r, ["idNumber"], "id") for r in raw.itertuples(index=False)]}, index=raw.index)
    fa = fa.join(st, on="pair_id")
    fa["type"] = _fa_type(fa)
    contrib = model.booster_.predict(val[cols], pred_contrib=True)[:, :-1]
    shap = pd.Series(np.abs(contrib).mean(axis=0), index=cols).sort_values(ascending=False)
    return fa, int((val["y"] == 0).sum()), shap


def fig_error_types(fa, n_neg):
    counts = fa["type"].value_counts()
    is_ident = counts.index.str.startswith("Identical name")
    order = pd.concat([counts[is_ident], counts[~is_ident]])   # identical-name types first, as one group
    share = order / order.sum()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(order))[::-1]
    n_ident = int(is_ident.sum())
    cols = ["#1f4e8c"] * n_ident + ["#8fb5e6"] * (len(order) - n_ident)
    ax.barh(y, 100 * share.values, height=0.6, color=cols)
    for yi, (k, n) in zip(y, order.items()):
        ax.text(100 * share[k] + 0.8, yi, f"{100 * share[k]:.0f}%  ({n})", va="center", fontsize=12, color=INK)
    # bracket that adds up the identical-name group, so the headline number is visible on the chart
    top, bottom = y[0], y[n_ident - 1]
    in_group = order.index.str.startswith("Identical name")
    xb = 100 * share.max() * 1.36
    ax.plot([xb - 1, xb, xb, xb - 1], [top + 0.3, top + 0.3, bottom - 0.3, bottom - 0.3], color=INK, lw=1.2)
    ax.text(xb + 1, (top + bottom) / 2, f"{share[in_group].sum():.0%} together\n({order[in_group].sum()} of {order.sum()})",
            va="center", fontsize=12, fontweight="bold", color="#1f4e8c")
    ax.set_yticks(y, order.index)
    ax.set_xlim(0, 100 * share.max() * 1.75)
    ax.set_xticks([])
    style(ax)
    ax.spines["bottom"].set_visible(False)
    idn = share[[k for k in share.index if k.startswith("Identical name")]].sum()
    fig.text(0.01, 0.97, f"{idn:.0%} of the remaining false alarms share an identical name",
             fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.90, f"Final model at {TARGET:.0%} recall: {len(fa)} false alarms among {n_neg:,} "
             f"non-matching validation pairs",
             fontsize=12, color=INK_2, va="top")
    fig.text(0.01, 0.01, "Validation pairs (error analysis is not done on test). Rules: notebook 09, section 3.",
             fontsize=10, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.85))
    fig.savefig(OUT / "poster-6-error-types.png")
    plt.close(fig)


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


def fig_shap(shap, top=12):
    s = shap.head(top)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    y = np.arange(len(s))[::-1]
    cols = ["#2f6fc0" if k.startswith("n_") else "#00977a" if k.startswith("r_") else "#b8c4d2"
            for k in s.index]
    ax.barh(y, s.values, height=0.6, color=cols)
    for yi, v in zip(y, s.values):
        ax.text(v + s.max() * 0.01, yi, f"{v:.2f}", va="center", fontsize=11, color=INK)
    ax.set_yticks(y, [FEATURE_NAME.get(k, k) for k in s.index])
    ax.set_xticks([])
    ax.set_xlim(0, s.max() * 1.12)
    style(ax)
    ax.spines["bottom"].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2f6fc0", label="name feature"),
                       Patch(color="#00977a", label="record field")],
              frameon=False, loc="lower right", fontsize=12)
    fig.text(0.01, 0.97, "What drives the final model", fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.905, f"Mean absolute SHAP value (log-odds) on the validation pairs, top {top} of "
             f"{len(shap)} features", fontsize=13, color=INK_2, va="top")
    fig.text(0.01, 0.01, "Not shown: the remaining 8 features each add less than 0.07; \"identical name\" adds 0 "
             "because the similarity scores already contain it.", fontsize=10, color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.86))
    fig.savefig(OUT / "poster-7-shap.png")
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
    fig_all_models(res)
    fig_features(res)
    fa, n_neg, shap = val_errors()
    fig_error_types(fa, n_neg)
    fig_shap(shap)
    print(fa["type"].value_counts().to_string())
    print(shap.round(3).to_string())
    print("wrote poster-1 ... poster-7 in reports/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
