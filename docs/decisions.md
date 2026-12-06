# Decisions

Anything that changes what a number means goes here, with a date and a reason.

## 2026-10-28 — Scope: three schemas only

Keep `Person`, `Company`, `Organization`. Drop `Occupancy`, `Succession`,
`Position`, `LegalEntity`, `Vessel` and the rest.

Reason: those records link a person to a job or a company to its successor.
They are not two names being compared, which is the problem we are studying.
Keeping them would mean our metrics average over two different tasks.

Effect: 755,540 rows becomes 439,194. Implemented as
`config.IN_SCOPE_SCHEMAS`, applied by `profile.in_scope_mask()`.

Update 2026-11-06: the filter now checks **both** sides. Before, only
`left_schema` was checked, which kept 2,860 mixed pairs such as
Company / LegalEntity (442,054 rows). Both sides must be a name-bearing entity
for the pair to be the comparison we study.

## 2026-10-28 — We do not compete on F1

Published baselines on this exact benchmark: 91.3% F1 rule-based, 99.0%
GPT-4o. We cannot beat those and will not try.

Our contribution is the operating-point analysis: fix recall where a bank must
fix it, then measure and explain the false positives that result.

## 2026-10-28 — Our false-positive counts are not alert rates

The dataset is post-blocking, so 76.9% of pairs are positive. Production
systems see the opposite because blocking discards millions of obvious
non-matches first. The write-up must state this, or every number in it reads
as more alarming than it is.

## 2026-11-13 — Name frequency: source, counting unit, duplicates, bands

Explored in `notebooks/03-name-frequency.ipynb`. Not yet in `src/`. (now in
`src/screening/name_features.py`)

**Source: `targets.simple`, not `names.txt`.** Both from the OpenSanctions
default collection, downloaded 2026-11-11 (the pairs are from 2025-12-09; older
exports need a data delivery token).
`names.txt` (3,159,271 lines) has every name string exactly once, so a full
name always has frequency 1. It counts spellings, not people: five people
called Thomas Mueller count once, one person with five spellings counts five
times. It also mixes in positions ("mayor" 64,277, "councillor" 32,711) and
securities. `targets.simple` has one row per entity (1,248,755) with name,
aliases and `schema`, so we can count per entity and per type.
Cross-check: the two sources put 82.2% of words in the same frequency band and
99.2% in the same or a neighbouring band (Spearman 0.78 overall, 0.85 for words
with 5+ entities). The remaining differences are positions, securities and
spelling variants in `names.txt`, and aliases shared by many people that
`names.txt` lists once (e.g. "siwy", "gruby").

**Counting unit: once per entity.** For each entity we take name + aliases,
normalise (`unidecode`, lowercase, non-alphanumerics to spaces) and count
- words (one-letter words dropped), as a set per entity;
- full names, with the sorted words as key, so "Thomas Mueller" and
  "MUELLER, Thomas" are one name (one-letter words kept here).

Separate tables for persons (`Person`) and for companies/organisations
(`Company`, `Organization`, `LegalEntity`; LegalEntity is outside the pair
scope but carries company names). Vessels, securities, wallets are not counted.

**Duplicates: same name + same birth date = one person.** Some people appear as
many unmerged entities, e.g. "Morten Austestad" 109 times and "Jorn Steinar
Seljelid" 77 times with the same birth date (Norway State-Owned Enterprises
Leadership); most other cases are one person in two sources (French Mayors and
Wikidata PEPs). Collapsing removes 34,422 person entities (3.3%); only 0.1% of
collapsed groups disagree on country.
Rejected: "same name + same source, no birth date" (would remove another
23,514). It merged distinct people with common names, e.g. 21 x "Muhammad
Aslam" on the Pakistan NACTA list, 18 x "Jose Carlos da Silva" among Brazilian
PEPs, 24 x "First National Bank" in US OCC actions: exactly the names whose
frequency the feature must capture. Entities without a birth date are never
collapsed.

**Bands, with 1 and 2 in one band.** `targets.simple` is the state after
OpenSanctions merged duplicates, i.e. after the decisions that are our labels:
a name shared by a positive pair counts once (one merged entity), by a
negative pair at least twice. Merging 1 and 2 removes most of this leak; a
small part remains at the 2/3 boundary (one other carrier: positive counts 2,
negative 3). Planned check: train with and without the name-frequency features
and compare. (done)

**Both features are kept: rarest shared word and rarest shared full name.**
On uncleaned pairs (persons), the share of negatives rises with the rarest
shared word from 0.9% (1-2 entities) to 46% (11-100) and 80% (>1000), and
with the rarest shared full name from 1.4% (1-2) to 37% (3-5) and 90% (6-20).
Within one word band the full name still separates (word band 11-100: 2.7%
negative if the full name is rare, 98% if 6-20), and vice versa, so each adds
information. To re-run after the cleaning. (superseded: tested in the final
evaluation, 2026-11-29)

## 2026-11-16 — Label leaks and data traps

Checked in `notebooks/06-label-leakage-checks.ipynb` on the uncleaned pairs
(439,194). Each property was tested on its own as a predictor of the label
(AUC; 0.5 = chance). Anything that predicts the label without reading the
names describes the labelling process, not the entities, and must never become
a feature.

| # | Property | Result | Handling |
| --- | --- | --- | --- |
| 1 | same source list on both sides | AUC 0.86; 27.7% vs 95.0% positive | never a feature |
| 2 | both IDs still exist in `targets.simple` | AUC 0.83; 21.1% vs 87.6% positive | never a feature; no lookup of entity data by ID |
| 3 | form of the ID (`NK-`, Wikidata `Q`, source ID) | AUC 0.92; source-id/source-id 0.9% positive | never a feature |
| 4 | self-pairs; duplicate pairs | 38,217 self-pairs, all positive; 37,346 duplicate rows in 8,088 groups, 10 groups with conflicting labels | cleaning |
| 5 | number of aliases | AUC 0.63-0.67 | not a feature |
| 6 | pairs per entity; size of connected component | AUC 0.84 / 0.80 | not a feature |
| 7 | which fields are present on both sides | AUC 0.79 (persons 0.80, companies 0.72) | record features: compare models with and without the "missing" categories |
| 8 | name frequency counted after the merge | rarest shared full name carried by 1 entity: 99.1% positive, 2: 86.1%, not found: 98.8% | frequency bands put 0, 1 and 2 together |

Reason for 2 and 3: when OpenSanctions merges records, the merged entity gets a
new ID and the old IDs disappear, so whether and how an ID still exists tells
whether the pair was merged. IDs are used only to keep entities on one side of
the train/test split.

The project brief quoted 92% accuracy for the rule "same source list =>
different entity"; on the in-scope pairs it is 84.1%.

**Giant connected component.** 252,590 pairs (57.5%) are linked into one
component through heavily sanctioned organisations that appear on many lists
(e.g. Hayat Tahrir al-Sham, IRISL, Uralvagonzavod, Alfa-Bank). Inside it 39%
of pairs are positive, outside 94%. A split by connected component therefore
cannot be balanced (one fold gets 57% of the data). Instead we split by
entity: each entity goes to the test side with probability 0.3, a pair is used
only if both entities are on the same side (62% of pairs kept). Results are
reported separately for the giant component and the rest.

## 2026-11-16 — Name features: the final 15, and why all of them stay

**Decision.** The name side uses 15 features (version 2 of notebook 04:
titles stripped from person names, extended legal-form list). Code:
`src/screening/name_features.py`, run with `make features-name`.

| Feature | What it measures |
| --- | --- |
| n_sim_sort, n_sim_set, n_jaro_winkler | best string similarity over all name/alias combinations |
| n_exact_name | same full name, ignoring word order |
| n_token_coverage, n_phonetic_match | share of words of the shorter name found in the longer one (spelling / Metaphone) |
| n_initials, n_numbers, n_script | initials compatible, numbers in the names, same writing system |
| n_lastname_status, n_firstname_status | comparison of the firstName / lastName fields |
| n_sim_core, n_legal_form | companies: similarity without legal form, legal forms compared |
| n_freq_word_band, n_freq_name_band | how many entities carry the rarest shared word / full name |

**Evidence** (uncleaned pairs, entity split, 5 repetitions, gradient boosting):

- At 99% recall: 2.92% false alarms with all 15, 19.68% with name similarity alone.
- No overfitting: train vs test gap 0.2 percentage points at 99% recall.
- Dropping the three weakest (n_script, n_initials, n_numbers): 3.13% instead
  of 2.92%, worse in 5 of 5 splits. The choice was made on an inner validation
  split of the training data, not on the test set.
- Ridge / Lasso reach only 5.2% / 5.9% at 99% recall: the features work partly
  through interactions, so linear weights are not used to rank them.
- Redundant but kept: n_exact_name, n_token_coverage, n_sim_set,
  n_phonetic_match each add little on their own (the other similarities carry
  the same information). Dropping them as a group is untested.

**Feature contract relaxed.** Numeric name features may be NaN where a value
is undefined (n_sim_core for persons, coverage when a name has only initials).
Gradient boosting libraries handle NaN directly; imputing would invent a
similarity. Categorical columns are never NaN; "no_name" marks pairs where one
side has no name.

**Still to redo on the cleaned data** with LightGBM / XGBoost and a holdout
fixed in advance; all numbers above are from the uncleaned in-scope pairs.
(done)

## 2026-11-25 — Record features: the final 4, and how missing fields are handled

**Decision.** The record side uses 4 features. Code:
`src/screening/record_features.py`, run with `make features-record`.
Evidence: notebook 05 (cleaned pairs, train + val only, 5 splits by
person group, LightGBM).

| Feature | What it measures |
| --- | --- |
| r_dob_status | birth dates compared: exact / partial_match / swapped / day_month_typo / same_year / close / different |
| r_country_status | country and nationality: same / different |
| r_id_status | ID numbers (idNumber field, not the record ID): same / different |
| r_address_sim | best similarity of the addresses, 0..1 |

- **r_dob_status is version 4** (notebook 05, section 5f): version 1 plus
  day/month swapped and a one-digit typo in day or month. False alarms do not
  change (2.73% → 2.71% at 99% recall), but far fewer of these true matches
  are missed (4 instead of 12 over 5 splits). Year "typos" stay "different":
  they are mostly different people (2–4% positive).
- **Dropped:** `r_dob_year_gap` (adds nothing, section 5d) and topics
  (assigned per list = source-list leak).
- **Kept although small:** country (+0.09 pp when left out, without missing
  information; better in 5 of 5 splits).

**Missing fields.** Which fields are present predicts the label on its own
(AUC 0.86 for a LightGBM on only the four 0/1 presence flags, notebook 05;
the simpler check in notebook 06, table above, gives 0.79): it describes how
the lists were built, not the entities. By default the model cannot see it
(`config.R_MISSING_POLICY = "different"`): "missing" becomes "different", a
missing address similarity becomes the median of the train + val pairs.
(Replaced on 2026-11-28 by a random real value, see that entry.)

| 99% recall, name + record | false alarms |
| --- | --- |
| names only | 3.86% |
| "missing" kept (optimistic) | 2.47% |
| **"different" stand-in (main result)** | **2.71%** |
| random stand-in (pessimistic) | 3.30% |

We report the range: comparing values cuts false alarms by 0.6–1.1 pp; the
rest up to 1.4 pp comes from the missingness pattern. Reweighting to remove
the pattern was considered and left out as too complex for what it adds.

## 2026-11-25 — Evaluation: the test set stays closed, development splits by person group

**Decision.** The split (`pairs_split.parquet`, notebook 02) is fixed:
train / val / test = 60 / 20 / 20 by entity group (groups from positive pairs
only, so a positive pair never crosses splits; negative pairs across splits
are dropped). All development work (feature choice, model comparison, error
analysis: notebooks 05, 07, 09) uses **train + val only**, with 5 repeated
inner splits **by person group** (30% of the groups to validation, salt per
repetition). The test pairs are used once, at the end, with the threshold
chosen on val.

**Why by person group and not by entity ID.** One real entity often has
several IDs (95% of IDs belong to an entity with at least two). Split by ID,
the same person sits on both sides, and the model looks better than it is:
+0.4 pp false alarms at 99% recall once the split respects the groups
(notebook 07, section 10, uncleaned pairs). The group split also drops fewer
pairs, because positive pairs always stay inside one group.

**Supersedes** the entity split of 2026-11-16 above.

## 2026-11-25 — Cleaned data: where the model stands before the final run

Notebook 05, cleaned pairs, train + val, 5 group splits, LightGBM default,
false alarms at 99% / 99.5% recall:

| Features | 99% | 99.5% |
| --- | --- | --- |
| names only (15) | 3.86% | 6.34% |
| names + record (4), missing as "different" | 2.71% | 3.86% |

Reproduced exactly from the feature files written by `make features`
(check run, 2026-11-25). Notebook 07 compares the models on these features;
the final number comes from the test pairs.

## 2026-11-28 — Entity export re-downloaded for the final run

**Decision.** The name frequencies now come from the `targets.simple` export of
2026-11-28 (1,254,048 entities; the 2026-11-11 export had 1,248,755). The
download URL always serves the current export, so anyone reproducing the repo
gets a newer file than ours; using a public, re-downloadable file is more
useful to a reader than exact numbers from a file nobody else can get.
`config.TARGETS_SIMPLE` holds the file name, and notebooks 03, 04 and 06 read
it from there. Everything from `make features` onwards is re-run on this
export, so the numbers in the entries above (dated 2026-11-25 and earlier) are
superseded by the final run.

## 2026-11-28 — Missing address: random real value instead of the median

**Problem** (found in an independent pre-test audit, confirmed on the data).
Under `R_MISSING_POLICY = "different"`, every missing `r_address_sim` got the
same value, the train + val median (0.74468). All 168,705 development pairs
without an address had exactly that value; among real addresses it occurs 11
times. A tree can isolate the constant, so the model still saw "no address",
which the policy is meant to hide (87% positive without an address, 50% with
one).

**Decision.** A missing address similarity is replaced by a real value drawn
at random from the train + val pairs that have an address (seed
`config.RANDOM_SEED`). The filled values then look like real ones, and
missingness is hidden for the address the same way it already was for the
categorical fields. Code: `record_features.apply_missing_policy`,
`scripts/03b_record_features.py`; test `test_policy_different_draws_real_addresses`.

**Effect** (audit, 5 group splits on train + val, LightGBM, 99% recall):
2.85% → about 3.10% false alarms, worse in all 5 splits. The earlier figure
was optimistic for the reason above. To be confirmed by the re-run of 07.

## 2026-11-28 — Final evaluation protocol, fixed before the test set is used

Written down before the one-time test run, so the run cannot be tuned to it.

- **Training and threshold.** Every model is trained on `train` only. The
  thresholds for 95 / 98 / 99 / 99.5% recall are chosen on `val`. The `test`
  pairs are scored once with these thresholds. No refit on train + val after
  the threshold is chosen (the threshold belongs to the fitted model).
- **Reported on test:** false-alarm rate (false alarms / negatives) and the
  recall actually reached, with a 95% interval from a bootstrap over entity
  groups. Precision and alerts per 1,000 pairs depend on the share of
  positives (train 71%, val 87%, test 88%) and are not headline numbers.
- **Models** (all with the settings chosen in notebook 07, LightGBM
  setting 0 = base setting, not tuned: 400 trees, learning rate 0.05):
  (a) fuzzy-only baseline: `n_sim_sort` as the score, no training (a bank
  without an ML layer); (b) logistic regression, name + record;
  (c) LightGBM, name features only; (d) LightGBM, name + record (final model);
  (e) LightGBM, name + record without the `n_freq_*` features (their residual
  leakage, see the entry of 2026-11-13).
- **Pairs without a name on one side are excluded from the evaluation** of
  all models (4,279 development pairs, 99.7% positive). The project compares
  two names; with a missing name there is nothing to compare, and the
  fuzzy-only score cannot rank them. The excluded count is reported.
- **Giant component / rest** on test: computed from the test pairs only.
- The run is tied to a commit: everything is committed before it starts.

## 2026-11-29 — Final evaluation implemented: `make evaluate`

The protocol of 2026-11-28 is now code: `src/screening/evaluate.py`,
`scripts/04_evaluate.py`, tests in `tests/test_evaluate.py`.

- `make evaluate-dry` runs everything with `val` in place of `test` (code
  check; thresholds and evaluation on the same pairs, so recall is met
  exactly). Its outputs are gitignored.
- `make evaluate` is the one-time run on `test`. It refuses to start with
  uncommitted changes and writes `reports/02-final-results.md` and
  `reports/figures/cost-curve-test.png`.
- Threshold rule: the highest score t such that alarming on all pairs with
  score >= t finds the target share of positives on val; ties are alarms.
  Checked against a brute-force search over all distinct scores on val.
- Dry run on val (LightGBM name + record, 99% recall): 2.98% false alarms;
  fuzzy-only baseline: 43.0%. Consistent with notebook 07.

## 2026-11-29 — Cost scenario: what a false alarm costs

The model gives a false-alarm rate; the poster and README translate it into
analyst cost. This is an illustrative scenario, not a measurement: we have no
cost data of our own.

**Cost of one false alarm = employer cost per hour of a first-line sanctions
analyst × minutes to clear one alert.**

**Who clears the alerts.** Only postings whose description is reviewing
sanctions screening alerts (first line) are used; general AML/KYC, due
diligence and data roles are left out.

| Company, role | Location | Gross salary | Posting |
| --- | --- | --- | --- |
| Wise, Sanctions Analyst ("sanctions alert handling for all alert types") | Tallinn, Estonia | €1,875–2,000 / month | https://wise.jobs/job/sanctions-analyst-in-tallinn-jid-134 |
| Wise, FinCrime Operations Analyst – Sanctions ("assessing whether alerts raised by our sanctions screening systems raise any sanctions concerns") | Tallinn, Estonia | €2,000 / month + RSUs | https://wise.jobs/job/fincrime-operations-analyst-sanctions-minimum-1-weekend-shift-per-week-in-tallinn-jid-2810 |
| Luminor, Sanctions Screening Specialist ("investigate alerts ... against sanctions, PEP lists") | Vilnius, Lithuania | €2,150–3,230 / month | https://luminorbank.teamtailor.com/jobs/7016651-sanctions-screening-specialist |
| Western Union, Specialist for Global Sanctions | Vilnius, Lithuania | €1,531–2,041 / month | https://en.cvbankas.lt/specialist-for-global-sanctions-aml-compliance-vilniuje/1-14065610 |
| Danske Bank, AML Officer in Transaction Sanctions Screening | Lithuania | €1,200–1,800 / month | https://cvonline.lt/en/vacancy/840120/danske-bank-lithuania/aml-officer-in-transaction-sanctions-screening-inquiries |
| Citi Sanctions Screening Hub, Sanctions Analyst | Warsaw, Poland | PLN 81,660–119,240 / year (≈ €1,600–2,350 / month) | https://jobs.citi.com/job/warsaw/sanctions-analyst/287/103418109536 |

**Hub scenario (Tallinn, Vilnius, Warsaw).** First-line sanctions analysts
earn about €2,000 gross per month. Employer cost adds the non-wage share:
5.5% in Lithuania (Eurostat 2025, https://ec.europa.eu/eurostat/product?code=ddn-20260331-2)
up to the EU average of 24.7% (Eurostat 2024,
https://ec.europa.eu/eurostat/web/products-eurostat-news/w/ddn-20250328-1),
i.e. € 25,000–32,000 per year, **€15–19 per hour** at 1,700 paid hours
(our assumption: full time minus leave and holidays).

**Western Europe scenario.** No first-line sanctions posting with a published
salary was found. Closest available: AML analyst, Germany, median base
€44,950 per year (Payscale, https://www.payscale.com/research/DE/Job=Anti-Money_Laundering_Analyst/Salary);
with the EU-average non-wage share ≈ €59,700 per year, **≈ €35 per hour**.
A broader role than first-line screening, so this is an upper scenario.

**Minutes per alert (industry estimates; no independent measurement found).**
15–30 minutes for a straightforward name-match review (sanctions.io,
https://www.sanctions.io/blog/building-the-business-case-for-aml-screening-technology;
Retail Banker International,
https://www.retailbankerinternational.com/comment/why-99-percent-sanctions-screening-alerts-false-positives/).
We use 20 minutes.

**Cost per false alarm, reported as two scenarios:**

| Scenario | Per hour | 20 min (used) | 15–30 min |
| --- | --- | --- | --- |
| Hub (Baltics, Poland) | €15–19 | **€6** | €4–10 |
| Western Europe | ≈ €35 | **€12** | €9–18 |

**Share of false alerts at a bank** (to scale per 10,000 alerts): 85–95% in
industry estimates (NameScan,
https://namescan.io/insights/insights-cost-of-false-positives-aml/). We use
95%: per 10,000 first-stage alerts, 9,500 are non-matches, and our false-alarm
rate is the share of those that still reach an analyst.
Cost = 9,500 × false-alarm rate × cost per false alarm.

**What the figure leaves out, so it is a lower bound of the real cost:** team
leads, quality assurance and second-line review of escalated alerts, office
and screening-software cost per analyst. Customer-side costs (delayed
payments) are not counted either.

**Caveats, stated next to every cost figure:** (1) minutes per alert and the
share of false alerts come from vendors and trade press that sell
false-positive reduction; (2) our negative pairs already passed the first
screening stage (decisions 2026-10-28), so a bank's own rate may differ;
(3) the cost of a missed true match (fines, legal risk) is not modelled: it is
why recall is fixed at 95–99.5% in the first place.

## 2026-11-29 — Why the operating point is 99% recall, not 100%

Checked after the final run, on test, with the final model (LightGBM, name +
record; thresholds from val). Post-hoc illustration only: nothing in the model
or the reported results was changed because of it.

| Target recall | False alarms | True matches missed on test |
| --- | --- | --- |
| 99% | 3.1% | 467 |
| 99.5% | 4.4% | 223 |
| 99.9% | 15.7% | 58 |
| 100% | 89.7% | 0 |

The last true matches look like non-matches (other script, conflicting birth
dates, near-empty records, some likely label errors), so reaching all of them
means alarming on almost everything. In addition, 100% on val does not
guarantee 100% on new data, our recall counts only pairs the first screening
stage proposed, and the labels are analyst decisions with known noise.
Banks set thresholds to a risk appetite rather than to zero misses, so we
report the whole curve (95–99.5%) and use 99% as the main operating point.

## 2026-11-29 — Poster figures: `make figures`

`scripts/05_poster_figures.py` draws the three poster figures from
`final_results_test.csv`. For the cost curve it re-scores test with the frozen
pipeline (same code and seed) and asserts that the numbers equal the saved
results, so no choice is made on test. Colours: blues for the older
approaches, accent `#c2378f` for the final model (validated against the
nearest blue: CVD ΔE 8.9, normal-vision ΔE 24.4, contrast ≥ 3:1 on white).
Every bar and marked point carries its value as text, so colour is never the
only cue. Ratio in the headline: 41.72% / 3.08% = 13.6×.
Update: figures 4–7 added (all models with intervals, feature groups, types of
the remaining false alarms, SHAP). Figures 6–7 use val, not test (error
analysis on val, entry of 2026-11-25): final model trained on train, 99%
threshold chosen on val; 211 false alarms among 7,086 val negatives (2.98%,
same as the dry run). "Identical name" (`n_exact_name`) gets SHAP 0: on all
400,595 pairs it is 1 exactly when `n_sim_sort` = 1, so it adds nothing the
similarity score does not already carry.

## 2026-11-29 — Notebook 05 follows the address fix

Notebook 05 builds its own "no missing information" variant (section 5). Its
numeric stand-in (`r_dob_year_gap`, `r_address_sim`) was still the median; it
is now a real value drawn at random with a fixed seed, the same rule as
`record_features.apply_missing_policy` (entry of 2026-11-28). Notebook 05 is
re-run, and its conclusions are rewritten from the new outputs.

## 2026-11-29 — Notebook text, README and licence brought up to the final state

- The conclusions and findings of notebooks 05, 07, 08 and 09 were rewritten
  from their re-run outputs (cleaned data, address fix); every number in the
  text was checked against the saved output. Outputs are cleared in git.
- README rewritten around the final test results, with limitations and the
  reproduction steps. Notebook 02 (cleaning and split) is a step of the
  pipeline: it writes `pairs_clean.parquet` and `pairs_split.parquet`.
- Code licensed MIT; the OpenSanctions data stay under CC BY-NC 4.0 and are
  not in the repository.

## 2026-12-04 — Figures 6–7 on test; two versions of every figure

**Change.** The error types (figure 6) and SHAP (figure 7) are now computed on
the test pairs, not on validation. The model is the frozen final model
(trained on train, 99% threshold chosen on val), so nothing is chosen from
these numbers; they only describe the model we report. The script asserts
that it finds the same 199 false alarms as `final_results_test.csv`.

**Why.** The rule "error analysis on val" (2026-11-25) was meant for
development, while the model could still change. Once the model was frozen,
keeping figures 6–7 on val left one deliverable with numbers from two
splits: the headline 3.08% from test, the 72% and SHAP from val. Robin
spotted this in the poster draft. Every number on the poster and in the
README now comes from the test run.

**Result on test.** 199 false alarms among 6,467 non-matches; identical
names 143 (71.9%; val gave 72% too). Shares of the total mean absolute SHAP
value: birth date 40%, name similarity (word order ignored) 16%, share of
words covered 9%, address similarity 8% (4th of 20, second record field),
Jaro-Winkler 5%. Figure 7 now shows these shares instead of raw log-odds.

**Two versions.** `make figures` writes the README version to
`reports/figures/` (white background, title and footnote inside the image)
and the poster version to `reports/figures/poster/` (transparent background,
light text for the dark poster layout, cyan accent for the final model, no
title or footnote: the layout carries them). Price-of-safety figure: 99.5%
recall now marked, x-axis starts at 93.6% (below that the final model falls
under the 1% floor of the log axis), y-axis label says "log scale, starts at
1%"; the baseline's 99.9% point (98.2%) is no longer labelled.

**README.** 93% less analyst time on false alarms (1 − 3.08/41.72) added; a
world compliance-cost figure added with its source [23]: Napier AI / AML
Index 2026–2027, $227.95bn for 2025 (global AML compliance, all regulated
firms; vendor estimate with GlobalData). It replaced the first choice,
LexisNexis $206.1bn (2023, financial-crime compliance of financial
institutions), as the more recent number; the two differ in scope.

## 2026-12-05 — Review fixes: birth-date numbers traceable, notebooks with outputs

Robin's review of the final PR (all five points accepted):

- **Birth-date numbers.** "False alarms 1.4% where both birth dates are known,
  4.0% where one is missing" were computed on test with the frozen model, but
  in an ad-hoc check whose code was not in the repo. `scripts/05_poster_figures.py`
  now writes them to `reports/03-final-model-details.md` (2,204 non-matches with
  both dates: 30 false alarms, 1.36%; 4,263 with one missing: 169, 3.96%),
  together with the numbers behind figures 6–7. Same values as before;
  independent check: counting pairs with a birth date on both sides directly
  from the raw columns gives the same 2,204 / 4,263.
- **Date reference.** The rule "error analysis on val" is in the entry of
  2026-11-25, not 2026-11-16; corrected in the entries of 2026-11-29 and 2026-12-04.
- **README, Reproduce.** Real clone URL; plain Python commands for every
  `make` target (Windows has no `make`).
- **Notebooks with outputs.** Until now outputs were stripped (rule from
  development: local paths, entity names). For grading, the notebooks are
  committed with outputs: GitHub renders them, so readers see tables and plots
  without 870 MB of data and 13 minutes of features. Checked: no local paths in
  any output; the only record names shown are 9 contradicting pairs in
  notebook 08 (public sanctions-list entries, OpenSanctions data, cited).
  Outputs of 05–09 are taken from the executed copies of the final run
  (2026-11-28/29), whose code cells are identical to the committed ones and
  whose numbers match the conclusions text; 02, 03 and 04 were re-run on
  2026-12-05. Re-running 02 rewrote `pairs_clean` and `pairs_split`: compared
  column by column with a backup taken before, the content is identical
  (only parquet metadata bytes differ), so the test results still stand.
  Absolute local paths in the outputs of 02 and 04 replaced by relative ones.
  03, 04 and 06 keep their banner: the text refers to the data of 2026-11-11,
  the outputs to the current export.

## 2026-12-05 — Poster figures for A0: vector, large fonts, short labels

Robin's second poster review (format A0 portrait; figures readable from 2 m).
The poster version of every figure (`reports/figures/poster/`) is now:
SVG with text as paths (same look everywhere) instead of PNG; fonts 1.54×
larger (base 20 pt instead of 13; value labels 20–24 pt); short one-line labels
("Name similarity (no ML)", "LightGBM, names only", "LightGBM, final"; error
types "Same name, nothing to compare" etc.); SHAP top 8 of 20 (the rest add 3%
or less each) without the legend, which covered bars (the colour key is a note
in the layout); the "72% together" label under the bracket; price of safety
from 95% recall, y-axis "False alarms (log scale)"; wider cost axis so no
label is cut. The README version is unchanged (12 SHAP features, long labels,
titles inside): on screen the longer labels are more informative. No numbers
changed.
Update (same day): the poster figures now follow Robin's mock-up exactly.
Price of safety: only the marked targets (95, 98, 99, 99.5, 99.9% recall),
joined by straight segments; the README keeps the full curve, which shows the
real shape between the targets. Final model's label and values in its accent
colour (cyan) in figures 1–3; leader line from the bracket to "72% together";
"How common the rarest word is". SVGs carry no creation date, so re-running
`make figures` changes no file unless a figure changes.

## 2026-12-06 — Poster figures: semibold font, sharp in Canva

Robin's third review. (1) Text in the poster figures in a semibold weight,
readable from a distance. DejaVu Sans has no semibold, so the poster version
now uses Lato Semibold (value labels of the final model in Lato Bold); the two
font files are in `assets/fonts/` under the SIL Open Font License, so the
figures look the same on every machine. The README version keeps DejaVu Sans.
(2) The figures in the exported poster were blurry although we upload SVG:
Canva rasterises an uploaded SVG at its nominal size, and ours declared
720 pt (960 px), so a 45 cm wide figure on A0 had about 55 dpi. The poster
SVGs now declare a 6x larger size with the same drawing (scaled viewBox), so
Canva renders them at about 5,800 px, about 300 dpi on A0. No numbers changed.

