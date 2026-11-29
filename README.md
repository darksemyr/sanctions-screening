# Same name, different person: what near-perfect recall costs in sanctions screening

Volodymyr Semerii and Robin Sandkötter · Introduction to Data Science (LTAT.02.002), University of Tartu, autumn 2026

Banks must check every customer and payment against sanctions lists. The check
runs on names, names never match exactly, and missing a real match is a legal
failure, so screening is tuned loosely and most alerts are the wrong person.
We do not ask "can we match names"; that is close to solved. We ask:

> If you must almost never miss a true match, how many false alarms does that
> force on you, and what kinds of names cause them?

## Result

At 99% recall on held-out test pairs, a gradient-boosted model that compares
names **and** record fields (birth date, country, ID number, address) raises
**3.1%** false alarms among non-matching pairs. Name similarity alone needs
**41.7%** to reach the same recall: **13.6× fewer false alarms**.

![False alarms at 99% recall](reports/figures/poster-1-false-alarms.png)

| Model (test set, thresholds chosen on validation) | False alarms at 99% recall | 95% interval |
| --- | --- | --- |
| Name similarity only (no ML) | 41.7% | 40.2–43.2% |
| Logistic regression, names + record | 5.9% | 5.2–6.5% |
| LightGBM, names only | 3.9% | 3.4–4.4% |
| **LightGBM, names + record (final)** | **3.1%** | **2.6–3.5%** |
| LightGBM, names + record, without name frequency | 4.5% | 3.9–5.0% |

Recall actually reached on test: 99.00–99.05% for every model. All recall
targets (95 / 98 / 99 / 99.5%) with intervals: [`reports/02-final-results.md`](reports/02-final-results.md).

**Safety gets expensive fast.** For the final model, false alarms rise from
1.4% at 95% recall to 3.1% at 99%, 4.4% at 99.5% and 15.7% at 99.9%; reaching
100% would flag 89.7% of all non-matches. Without ML the curve explodes much
earlier.

![The price of safety](reports/figures/poster-2-price-of-safety.png)

**What remains is mostly "same name, different person".** 72% of the final
model's false alarms are pairs with an identical name or alias; for most of
them no birth date or ID number is recorded on both sides, so no model can
separate them with these data. Birth date is by far the most important
feature; where both birth dates are known, false alarms fall to 1.4% (4.0%
where one is missing).

![Types of the remaining false alarms](reports/figures/poster-6-error-types.png)

**In money (a rough estimate).** Per 10,000 alerts, of which about 9,500 are
non-matches, analyst time for the false alarms at 99% recall comes to about
€1.8k–3.5k with the final model against €24k–48k with name similarity alone,
at €6–12 per reviewed alert (salaries of first-line sanctions analysts in
Baltic/Polish hubs and Western Europe × 20 minutes per alert). The sources and
assumptions are in [`docs/decisions.md`](docs/decisions.md) (2026-11-29); see
Limitations.

More figures: [all models at every recall target](reports/figures/poster-4-all-models.png) ·
[what the feature groups add](reports/figures/poster-5-features.png) ·
[what drives the model (SHAP)](reports/figures/poster-7-shap.png) ·
[cost per 10,000 alerts](reports/figures/poster-3-cost.png).

## How we got there

- **Data.** OpenSanctions matcher training pairs: 755,540 pairs of records,
  each judged by an analyst as the same entity or not. We keep pairs where both
  sides are a Person, Company or Organization (439,194), remove self-pairs,
  duplicates and pairs with both labels (400,595 left), and leave out the 5,316
  pairs where one side has no name.
- **Split by entity, not by row.** IDs linked by positive pairs form one real
  entity; whole entities go to train / validation / test (60 / 20 / 20), so no
  entity is on both sides. A split by ID would put the same person in training
  and test under another ID (notebook 07, section 10).
- **Features compare the two records, never copy them.** 15 name features
  (several similarity scores, token coverage, phonetics, script, legal form,
  how common the name is) and 4 record features (birth date with typo and
  day/month-swap handling, country, ID number, address).
- **Leakage checks.** Which source list a record comes from predicts the label
  on its own (notebook 06), so source lists and topics are excluded. Which
  fields are *missing* also predicts the label (AUC 0.86), so missing values
  are hidden from the model: a missing category becomes "different" and a
  missing address gets a random real value.
- **Models.** Fuzzy name score (a bank without ML), logistic regression,
  HistGradientBoosting, XGBoost and LightGBM. The three tree models tie on the
  development splits; LightGBM with default settings is the final model.
- **Evaluation.** Models are compared by false alarms at a fixed, very high
  recall, not by accuracy or AUC. The protocol was written down before the
  test set was touched (`docs/decisions.md`, 2026-11-28): train on train,
  choose thresholds on validation, score the test pairs once, report intervals
  from a bootstrap over entity groups.

Every decision, with its evidence and date, is logged in
[`docs/decisions.md`](docs/decisions.md).

## Limitations

- **Not real screening traffic.** The pairs were already proposed by a
  candidate generator and judged by analysts: 88% of the test pairs are true
  matches, whereas 85–95% of a bank's alerts are false. The false-alarm
  *rate* carries over; counts, precision and costs per alert depend on the mix.
- **Recall is relative to the first stage.** True matches the candidate
  generator never proposed are not in the data.
- **Labels are analyst decisions, not ground truth.** We found a few
  contradictions and identical-name negatives with identical birth dates that
  look like label errors (notebook 08).
- **Name frequency carries a known residual leak.** It is counted on today's
  entity export, after OpenSanctions merged records. Without these features
  the final model needs 4.5% instead of 3.1%; the true gain lies in between.
- **Missing fields are hidden imperfectly.** Depending on how they are
  handled, development results range from 2.5% to 3.3% false alarms at 99%
  recall (notebook 05, section 5e); we report the middle policy.
- **The cost figures are very rough.** They only show the order of magnitude:
  minutes per alert and the share of false alerts come from industry and
  vendor sources, and only analyst time is counted. A proper estimate (measured
  review times, full cost per analyst in a bank) is open for future work.
- **Early development runs saw today's test pairs.** Before the split existed,
  the first model comparisons (uncleaned data) ran on all pairs. The decisions
  taken then (tree models tie, default settings) were re-checked on train +
  validation only and did not change.
- **Scope.** Vessels (7,550 pairs), aircraft (84) and generic legal entities
  (6,424) also carry names but are identified mainly by registration numbers
  or mix persons and companies; extending the model to them is future work.
- **The name-frequency export changes daily.** We used the OpenSanctions
  entity export of 2026-11-28; a later download gives slightly different
  numbers.

## Reproduce

Tested with Python 3.13–3.14.

```bash
git clone <this repo> && cd sanctions-screening
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# data (not in git): the pairs (391 MB) and the entity export (480 MB)
curl -L -o data/raw/pairs-20251209.json.gz \
  https://data.opensanctions.org/contrib/training/pairs-20251209.json.gz
curl -L -o data/raw/targets.simple-20261128.csv \
  https://data.opensanctions.org/datasets/latest/default/targets.simple.csv

make data            # ~95 s: nested JSON -> flat parquet
make profile         # ~20 s: reports/01-data-profile.md
# run notebooks/02-eda-cleaning-split.ipynb: writes pairs_clean + pairs_split
make features        # ~13 min: name + record features
make test            # all tests
make evaluate-dry    # the final evaluation on validation pairs (code check)
make evaluate        # the one run on test (refuses with uncommitted changes)
make figures         # reports/figures/poster-*.png
```

If you save the entity export under another date, change `TARGETS_SIMPLE` in
`src/screening/config.py`.

## Layout

```
src/screening/        importable code
  config.py           every path and every scope decision, in one place
  parse.py            JSON Lines -> flat table
  profile.py          the data profile report
  lists.py            safe access to the list-valued pair columns
  name_features.py    the 15 name features (n_)
  record_features.py  the 4 record features (r_) and the missing-value policy
  evaluate.py         final evaluation: thresholds, bootstrap, all models
scripts/              thin runners, numbered in execution order (01–05)
notebooks/            exploration and evidence (02 also writes the cleaned data and the split)
reports/              generated results and figures; never hand-edited
tests/                pytest
docs/                 data dictionary and the decision log
data/                 gitignored; rebuilt from the URLs above
```

Notebooks explore, scripts produce: a number in this README comes from
`scripts/04_evaluate.py` or `scripts/05_poster_figures.py`, not from a
notebook. Notebooks 03, 04 and 06 document how the features were chosen and
keep their results on the data of 2026-11-11; notebooks 05, 07, 08 and 09
hold the development results on the cleaned data.

## Data and licence

- Pairs: OpenSanctions matcher training data, 2025-12-09
  ([docs](https://www.opensanctions.org/docs/opensource/pairs/),
  [benchmark paper](https://arxiv.org/abs/2603.11051)).
- Entity export: OpenSanctions `targets.simple.csv`, default collection,
  2026-11-28.
- Both are © OpenSanctions under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
  (non-commercial use, attribution). They are not included in this repository,
  and no derived dataset is published.
- Code: MIT licence, see [`LICENSE`](LICENSE).
