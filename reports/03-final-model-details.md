# Final model on the test pairs: error types, SHAP, birth dates

Written by `scripts/05_poster_figures.py`. Frozen final model (LightGBM, names + record),
trained on train, threshold for 99% recall chosen on validation, applied once to the test pairs.
Descriptive only: nothing is chosen from these numbers (docs/decisions.md, 2026-12-04).

## False alarms by birth-date availability

| Group | Non-matching pairs | False alarms | False-alarm rate |
| --- | ---: | ---: | ---: |
| Both birth dates known | 2,204 | 30 | 1.36% |
| At least one birth date missing | 4,263 | 169 | 3.96% |
| All non-matching test pairs | 6,467 | 199 | 3.08% |

"Known" = at least one birth date recorded on each side (raw values, as in notebook 09).

## Types of the false alarms (figure 6)

199 false alarms; identical name or alias: 143 (71.9%).

| Type | False alarms | Share |
| --- | ---: | ---: |
| Identical name, nothing else to compare | 115 | 57.8% |
| Identical name, record fields differ | 23 | 11.6% |
| One name contained in the other | 19 | 9.5% |
| Near-identical spelling | 17 | 8.5% |
| Different script | 10 | 5.0% |
| Identical name, label doubtful | 5 | 2.5% |
| Company: same name, other legal form | 4 | 2.0% |
| Other | 4 | 2.0% |
| Common name | 2 | 1.0% |

## What drives the model (figure 7)

| Rank | Feature | Mean absolute SHAP (log-odds) | Share |
| ---: | --- | ---: | ---: |
| 1 | Birth date (`r_dob_status`) | 3.479 | 40.2% |
| 2 | Name similarity (word order ignored) (`n_sim_sort`) | 1.417 | 16.4% |
| 3 | Share of words covered (`n_token_coverage`) | 0.821 | 9.5% |
| 4 | Address similarity (`r_address_sim`) | 0.706 | 8.2% |
| 5 | Name similarity (Jaro-Winkler) (`n_jaro_winkler`) | 0.440 | 5.1% |
| 6 | Company name without legal form (`n_sim_core`) | 0.421 | 4.9% |
| 7 | How common the rarest shared word is (`n_freq_word_band`) | 0.327 | 3.8% |
| 8 | Last name (`n_lastname_status`) | 0.226 | 2.6% |
| 9 | Name similarity (shared words) (`n_sim_set`) | 0.204 | 2.4% |
| 10 | Country / nationality (`r_country_status`) | 0.147 | 1.7% |
| 11 | First name (`n_firstname_status`) | 0.141 | 1.6% |
| 12 | How common the full name is (`n_freq_name_band`) | 0.074 | 0.8% |
| 13 | Same or different script (`n_script`) | 0.069 | 0.8% |
| 14 | Names sound alike (`n_phonetic_match`) | 0.060 | 0.7% |
| 15 | Legal form (`n_legal_form`) | 0.055 | 0.6% |
| 16 | Initials compatible (`n_initials`) | 0.035 | 0.4% |
| 17 | ID number (`r_id_status`) | 0.029 | 0.3% |
| 18 | Numbers in the name (`n_numbers`) | 0.010 | 0.1% |
| 19 | Person or company (`is_person`) | 0.000 | 0.0% |
| 20 | Identical name or alias (`n_exact_name`) | 0.000 | 0.0% |
