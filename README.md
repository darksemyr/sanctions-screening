# Same name, different person: what near-perfect recall costs in sanctions screening

Volodymyr Semerii and Robin Sandkötter · Introduction to Data Science (LTAT.02.002), University of Tartu, autumn 2026

*The project was done with the assistance of Claude Opus 5.5 (Anthropic) [21]; see [Acknowledgements](#acknowledgements).*

Banks must check every customer and payment against sanctions lists. The check
runs on names, names never match exactly, and missing a real match is a legal
failure, so screening is tuned loosely and most alerts are the wrong person
(industry estimates put 85–95% of sanctions alerts as false [19]). Regulated
firms spend an estimated $228 billion a year on anti-money-laundering
compliance worldwide (2025 estimate) [23]; sanctions screening is one part of it.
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
model's false alarms on the test pairs (143 of 199) have an identical name or
alias; for most of them no birth date or ID number is recorded on both sides,
so no model can separate them with these data. Birth date is by far the most
important feature (40% of the total SHAP value), followed by name similarity;
address similarity comes fourth of 20 features (8%), the second record field
after birth date. Where both birth dates are known, false alarms fall to 1.4%
(4.0% where one is missing; [`reports/03-final-model-details.md`](reports/03-final-model-details.md)).

![Types of the remaining false alarms](reports/figures/poster-6-error-types.png)

**In money (a rough estimate).** Per 10,000 alerts, of which about 9,500 are
non-matches [19], analyst time for the false alarms at 99% recall comes to about
€1.8k–3.5k with the final model against €24k–48k with name similarity alone,
at €6–12 per reviewed alert. That is **about 93% less** analyst time on false
alarms (1 − 3.08 / 41.72), whatever the price per alert:

| Input | Value | Sources |
| --- | --- | --- |
| Gross salary, first-line sanctions analyst, Baltic/Polish hubs | ≈ €2,000 / month | Wise, Tallinn [8, 9]; Luminor, Vilnius [10]; Western Union, Vilnius [11]; Danske Bank, Lithuania [12]; Citi, Warsaw [13] |
| Gross salary, Western Europe (AML analyst, Germany; broader role, upper scenario) | €44,950 / year | Payscale [14] |
| Employer costs on top of wages (non-wage share of labour costs) | 5.5% (Lithuania) to 24.7% (EU average) | Eurostat [15, 16] |
| Paid hours per year | 1,700 | our assumption |
| Minutes to clear one false alert | 15–30 (we use 20) | sanctions.io [17]; Retail Banker International [18] |
| Share of alerts that are false | 85–95% (we use 95%) | NameScan [19] |
| **Cost per false alarm** | **≈ €6 (hub) / €12 (Western Europe)**, range €4–18 | |

Cross-check: Retail Banker International puts a direct review at $15–25 per
alert [18]. Details and arithmetic: [`docs/decisions.md`](docs/decisions.md)
(2026-11-29); see Limitations.

More figures: [all models at every recall target](reports/figures/poster-4-all-models.png) ·
[what the feature groups add](reports/figures/poster-5-features.png) ·
[what drives the model (SHAP)](reports/figures/poster-7-shap.png) ·
[cost per 10,000 alerts](reports/figures/poster-3-cost.png).

## How we got there

- **Data.** OpenSanctions matcher training pairs [1, 2]: 755,540 pairs of
  records, each judged by an analyst as the same entity or not. We keep pairs where both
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
- **Models.** Fuzzy name score (a bank without ML; RapidFuzz [7]), logistic
  regression and HistGradientBoosting (scikit-learn [6]), XGBoost [5] and
  LightGBM [4]. The three tree models tie on the development splits, as
  benchmarks of gradient-boosted trees on tabular data would suggest [22];
  LightGBM in its base setting, not tuned (400 trees, learning rate 0.05), is
  the final model. Feature contributions are SHAP values [20] from LightGBM's
  built-in TreeSHAP.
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
  vendor sources [17–19], and only analyst time is counted. A proper estimate (measured
  review times, full cost per analyst in a bank) is open for future work.
- **Early development runs saw today's test pairs.** Before the split existed,
  the first model comparisons (uncleaned data) ran on all pairs. The decisions
  taken then (tree models tie, base setting kept) were re-checked on train +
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
git clone https://github.com/darksemyr/sanctions-screening.git && cd sanctions-screening
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# data (not in git): the pairs (391 MB) and the entity export (480 MB)
curl -L -o data/raw/pairs-20251209.json.gz \
  https://data.opensanctions.org/contrib/training/pairs-20251209.json.gz
curl -L -o data/raw/targets.simple-20261128.csv \
  https://data.opensanctions.org/datasets/latest/default/targets.simple.csv
# the third download, used by notebook 02 (EDA + split) and notebook 03:
curl -L -o data/raw/names.txt \
  https://data.opensanctions.org/datasets/latest/default/names.txt

make data            # ~95 s: nested JSON -> flat parquet
make profile         # ~20 s: reports/01-data-profile.md
# run notebooks/02-eda-cleaning-split.ipynb: writes pairs_clean + pairs_split
make features        # ~13 min: name + record features
make test            # all tests
make evaluate-dry    # the final evaluation on validation pairs (code check)
make evaluate        # the one run on test (refuses with uncommitted changes)
make figures         # reports/figures/poster-*.png (README) and reports/figures/poster/*.svg (poster: vector, A0)
```

**Without `make` (Windows).** Each target is one Python command; in
PowerShell, use `curl.exe` instead of `curl` for the downloads above.

```powershell
python scripts/01_parse.py               # make data
python scripts/02_profile.py             # make profile
# run notebooks/02-eda-cleaning-split.ipynb
python scripts/03a_name_features.py      # make features (1/2)
python scripts/03b_record_features.py    # make features (2/2)
python -m pytest -q                      # make test
python scripts/04_evaluate.py --dry-run  # make evaluate-dry
python scripts/04_evaluate.py            # make evaluate
python scripts/05_poster_figures.py      # make figures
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
assets/fonts/         Lato Semibold/Bold for the poster figures (SIL Open Font License, OFL.txt)
data/                 gitignored; rebuilt from the URLs above
```

Notebooks explore, scripts produce: a number in this README comes from
`scripts/04_evaluate.py` or `scripts/05_poster_figures.py`, not from a
notebook. Notebooks 03, 04 and 06 document how the features were chosen and
keep their results on the data of 2026-11-11; notebooks 05, 07, 08 and 09
hold the development results on the cleaned data. All notebooks are committed with
their outputs, so tables and plots can be read on GitHub without the data.

## Data and licence

- Pairs: OpenSanctions matcher training data, 2025-12-09 [1, 2].
- Entity export: OpenSanctions `targets.simple.csv`, default collection,
  2026-11-28 [3].
- Both are © OpenSanctions under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
  (non-commercial use, attribution). They are not included in this repository,
  and no derived dataset is published.
- Code: MIT licence, see [`LICENSE`](LICENSE).

## Acknowledgements

The project was done with the assistance of Claude Opus 5.5 (Anthropic) [21],
used for code, analysis, an independent pre-test audit of the pipeline, the
literature and cost research, and drafting text. All decisions, results and
their verification are logged in `docs/decisions.md`; the authors are
responsible for the content.

## References

Data and benchmark
1. OpenSanctions. *Matcher training data (pairs), release 2025-12-09.* https://www.opensanctions.org/docs/opensource/pairs/ (data: https://data.opensanctions.org/contrib/training/pairs-20251209.json.gz)
2. Smith, C., Sesodia, M., Lindenberg, F., & Schroeder de Witt, C. (2026). *OpenSanctions Pairs: Large-Scale Entity Matching with LLMs.* arXiv:2603.11051. https://arxiv.org/abs/2603.11051
3. OpenSanctions. *Default collection, `targets.simple.csv`, export of 2026-11-28.* https://data.opensanctions.org/datasets/latest/default/targets.simple.csv

Software and methods
4. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017. https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree
5. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD 2016. https://doi.org/10.1145/2939672.2939785
6. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
7. Bachmann, M. *RapidFuzz.* https://github.com/rapidfuzz/RapidFuzz

Cost estimate (salaries, labour costs, alert handling; accessed 2026-11-29)
8. Wise. *Sanctions Analyst, Tallinn* (job posting). https://wise.jobs/job/sanctions-analyst-in-tallinn-jid-134
9. Wise. *FinCrime Operations Analyst – Sanctions, Tallinn* (job posting). https://wise.jobs/job/fincrime-operations-analyst-sanctions-minimum-1-weekend-shift-per-week-in-tallinn-jid-2810
10. Luminor. *Sanctions Screening Specialist, Vilnius* (job posting). https://luminorbank.teamtailor.com/jobs/7016651-sanctions-screening-specialist
11. Western Union. *Specialist for Global Sanctions, AML Compliance, Vilnius* (job posting). https://en.cvbankas.lt/specialist-for-global-sanctions-aml-compliance-vilniuje/1-14065610
12. Danske Bank. *AML Officer in Transaction Sanctions Screening Inquiries* (job posting). https://cvonline.lt/en/vacancy/840120/danske-bank-lithuania/aml-officer-in-transaction-sanctions-screening-inquiries
13. Citi. *Sanctions Analyst, Warsaw* (job posting). https://jobs.citi.com/job/warsaw/sanctions-analyst/287/103418109536
14. Payscale. *Average Anti-Money Laundering Analyst Salary in Germany* (2026). https://www.payscale.com/research/DE/Job=Anti-Money_Laundering_Analyst/Salary
15. Eurostat (2025). *EU hourly labour costs ranged from €11 to €55 in 2024.* https://ec.europa.eu/eurostat/web/products-eurostat-news/w/ddn-20250328-1
16. Eurostat (2026). *EU hourly labour costs ranged from €12 to €57 in 2025.* https://ec.europa.eu/eurostat/product?code=ddn-20260331-2
17. sanctions.io. *Building the business case for AML screening technology.* https://www.sanctions.io/blog/building-the-business-case-for-aml-screening-technology
18. Retail Banker International. *Why 99 percent of sanctions screening alerts are false positives.* https://www.retailbankerinternational.com/comment/why-99-percent-sanctions-screening-alerts-false-positives/
19. NameScan. *The cost of false positives in AML.* https://namescan.io/insights/insights-cost-of-false-positives-aml/

Explanation and context
20. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017. https://arxiv.org/abs/1705.07874
21. Anthropic (2026). *Claude Opus 5.5* [large language model]. https://www.anthropic.com/claude
22. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022. https://arxiv.org/abs/2207.08815
23. Napier AI & GlobalData (2026). *Napier AI / AML Index 2026–2027.* Global AML compliance cost estimated at US$227.95 billion in 2025 (US$239.74 billion in 2024); vendor estimate, reported by FinTech Global, Nov 2026. https://fintech.global/?p=263075
