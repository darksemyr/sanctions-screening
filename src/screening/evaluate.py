"""Final evaluation: train on train, choose thresholds on val, score test once.

The protocol is fixed in docs/decisions.md (2026-11-28, "Final evaluation
protocol"); this module implements it. Run it with scripts/04_evaluate.py.

Five scorers are compared at 95 / 98 / 99 / 99.5% recall:
    baseline       n_sim_sort as the score, no training (a bank without ML)
    logreg         logistic regression, name + record features
    lgbm_name      LightGBM, name features only
    lgbm_full      LightGBM, name + record features (the final model)
    lgbm_no_freq   LightGBM, name + record without the n_freq_* features

The headline metric is the false-alarm rate (false alarms / negative pairs)
together with the recall actually reached, with a 95% interval from a
bootstrap over entity groups.

tests/test_evaluate.py checks the threshold and counting functions.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from screening import config as C

RECALLS = [0.95, 0.98, 0.99, 0.995]        # operating points in the report
CURVE_RECALLS = np.round(np.arange(0.90, 0.9951, 0.0025), 4)   # for the cost curve
N_BOOT = 1000                              # bootstrap repetitions

# Settings chosen in notebook 07 (section 6: setting 0, our untuned base setting;
# not LightGBM's library defaults of 100 trees / learning rate 0.1).
LGBM_PARAMS = {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20}
LOGREG_PARAMS = {"C": 1.0}


# --- 1. Data ---------------------------------------------------------------

def load_pairs():
    """All labelled pairs of PAIRS_SPLIT with both feature files joined.

    Pairs without a name on one side are dropped (decisions.md 2026-11-28):
    there are no two names to compare. Returns (df, n_dropped_per_split).
    """
    pairs = pd.read_parquet(C.PAIRS_SPLIT, columns=["pair_id", "left_id", "right_id", "judgement",
                                                    "left_schema", "split", "entity_group"])
    feats = pd.read_parquet(C.FEATURES_NAME).merge(pd.read_parquet(C.FEATURES_RECORD),
                                                   on="pair_id", validate="one_to_one")
    df = pairs.merge(feats, on="pair_id", how="left", validate="one_to_one")
    assert df["n_sim_sort"].notna().sum() + (df["n_initials"] == "no_name").sum() == len(df), \
        "pairs without features: re-run make features"
    df = df[df["judgement"].isin(["positive", "negative"])].copy()
    df["y"] = (df["judgement"] == "positive").astype(int)
    df["is_person"] = (df["left_schema"] == "Person").astype(int)

    no_name = df["n_initials"] == "no_name"
    dropped = df.loc[no_name, "split"].value_counts().to_dict()
    return df[~no_name].reset_index(drop=True), dropped


def feature_columns(df):
    """Feature lists for each model (same columns as notebook 07)."""
    name = [c for c in df.columns if c.startswith("n_")]
    record = [c for c in df.columns if c.startswith("r_")]
    no_freq = [c for c in name if not c.startswith("n_freq_")]
    return {
        "logreg": name + record + ["is_person"],
        "lgbm_name": name + ["is_person"],
        "lgbm_full": name + record + ["is_person"],
        "lgbm_no_freq": no_freq + record + ["is_person"],
    }


# --- 2. Models -------------------------------------------------------------

def make_model(name, X):
    if name == "logreg":
        cat = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        num = [c for c in X.columns if c not in cat]
        pre = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        return make_pipeline(pre, LogisticRegression(max_iter=2000, random_state=C.RANDOM_SEED, **LOGREG_PARAMS))
    return LGBMClassifier(random_state=C.RANDOM_SEED, verbose=-1, **LGBM_PARAMS)


def baseline_score(df):
    """Score of the fuzzy-only baseline: higher = more likely the same entity.

    Input: a DataFrame of pairs (pairs without a name are already removed).
    Output: a NumPy array with one score per row, in the same order as df.
    No training: this is what a bank without an ML layer would rank by.
    """
    return df["n_sim_sort"].to_numpy(dtype=float)


def fit_and_score(train, scored, cols_by_model):
    """Train every model on `train`, return {model: scores} for each frame in `scored`.

    scored: dict like {"val": val_df, "test": test_df}.
    Returns {"val": {model: array}, "test": {model: array}}.
    """
    out = {k: {"baseline": baseline_score(d)} for k, d in scored.items()}
    for name, cols in cols_by_model.items():
        model = make_model(name, train[cols]).fit(train[cols], train["y"])
        for k, d in scored.items():
            out[k][name] = model.predict_proba(d[cols])[:, 1]
    return out


# --- 3. Thresholds ---------------------------------------------------------

def threshold_for_recall(y, score, recall):
    """The highest threshold t such that alarming on all pairs with score >= t
    finds at least `recall` of the positive pairs in (y, score).

    Used on val only. Ties count as alarms (a score equal to t is an alarm).
    Example: y=[1,0,1,1], score=[.9,.8,.8,.1], recall=0.5 -> 0.8
    (with t=0.9 only 1 of 3 positives = 33% is found; with t=0.8, 2 of 3 = 67%).
    Returns a float.
    """
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    needed = int(np.ceil(recall * y.sum()))          # positives that must be found
    order = np.argsort(-score, kind="stable")         # highest score first
    found = np.cumsum(y[order])                       # positives found after the top k pairs
    k = int(np.searchsorted(found, needed))           # first position where enough are found
    k = min(k, len(y) - 1)
    return float(score[order][k])                     # its score; ties with it are alarms too


def evaluate_at_threshold(y, score, threshold):
    """Alarm on every pair with score >= threshold and count the result.

    Returns a dict with:
        alerts          number of pairs with an alarm
        false_alarms    alarms on negative pairs (y == 0)
        fa_rate         false_alarms / number of negative pairs
        recall_reached  alarms on positive pairs / number of positive pairs
    """
    y = np.asarray(y)
    alarm = np.asarray(score, dtype=float) >= threshold
    negatives = int((y == 0).sum())
    positives = int((y == 1).sum())
    false_alarms = int((alarm & (y == 0)).sum())
    return {"alerts": int(alarm.sum()),
            "false_alarms": false_alarms,
            "fa_rate": false_alarms / max(negatives, 1),
            "recall_reached": int((alarm & (y == 1)).sum()) / max(positives, 1)}


# --- 4. Uncertainty --------------------------------------------------------

def bootstrap_ci(y, score, threshold, groups, n_boot=N_BOOT, seed=C.RANDOM_SEED):
    """95% interval for fa_rate and recall_reached at a fixed threshold.

    Resamples entity groups (not pairs) with replacement: pairs of the same
    entity are not independent, so resampling pairs would make the interval
    too narrow. The threshold stays fixed: it was chosen on val.
    """
    y = np.asarray(y)
    alarm = np.asarray(score) >= threshold
    codes, uniq = pd.factorize(np.asarray(groups))
    rng = np.random.default_rng(seed)
    fa, rc = np.empty(n_boot), np.empty(n_boot)
    neg, pos = (y == 0), (y == 1)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes]
        fa[b] = (w * (alarm & neg)).sum() / max((w * neg).sum(), 1)
        rc[b] = (w * (alarm & pos)).sum() / max((w * pos).sum(), 1)
    q = lambda a: (float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975)))
    return {"fa_rate_ci": q(fa), "recall_ci": q(rc)}


def giant_component(d):
    """Label pairs in the largest connected component of d (pairs of d only)."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in zip(d["left_id"], d["right_id"]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    comp = d["left_id"].map(find)
    return np.where(comp == comp.value_counts().index[0], "giant", "rest")


# --- 5. The whole run ------------------------------------------------------

def run(eval_split="test"):
    """Train on train, thresholds on val, evaluate on eval_split.

    eval_split="val" is the dry run: it checks the code without touching test
    (the recall is then reached exactly, because thresholds come from the same pairs).
    """
    df, dropped = load_pairs()
    train, val, ev = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", eval_split))
    ev = ev.assign(group=giant_component(ev))
    cols = feature_columns(df)
    scores = fit_and_score(train, {"val": val, "eval": ev}, cols)

    rows, curve = [], []
    for model in scores["val"]:
        for r in RECALLS:
            t = threshold_for_recall(val["y"], scores["val"][model], r)
            res = evaluate_at_threshold(ev["y"], scores["eval"][model], t)
            res.update(bootstrap_ci(ev["y"], scores["eval"][model], t, ev["entity_group"]))
            for g in ("giant", "rest"):
                m = (ev["group"] == g).to_numpy()
                res[f"fa_rate_{g}"] = evaluate_at_threshold(ev["y"][m], scores["eval"][model][m], t)["fa_rate"]
            rows.append({"model": model, "target_recall": r, "threshold": t, **res})
        for r in CURVE_RECALLS:
            t = threshold_for_recall(val["y"], scores["val"][model], r)
            res = evaluate_at_threshold(ev["y"], scores["eval"][model], t)
            curve.append({"model": model, "target_recall": r, **res})
    info = {"eval_split": eval_split, "n_train": len(train), "n_val": len(val), "n_eval": len(ev),
            "eval_negatives": int((ev["y"] == 0).sum()), "eval_positive_share": float(ev["y"].mean()),
            "dropped_no_name": dropped, "features": {k: len(v) for k, v in cols.items()}}
    return pd.DataFrame(rows), pd.DataFrame(curve), info
