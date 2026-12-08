**False alarm rate (%) with no planted problem, alpha 0.05, 1,000 seeds per cell**

| Test | Rule | n = 30 | n = 100 | n = 300 | n = 1000 |
|---|---|---|---|---|---|
| Drift, continuous | PSI ≥ 0.1 | 99.9 | 86.0 | 10.2 | 0.0 |
| Drift, continuous | PSI ≥ 0.25 | 96.0 | 23.9 | 0.0 | 0.0 |
| Drift, continuous | scipy KS (default) | 3.0 | 3.2 | 4.0 | 4.8 |
| Drift, continuous | scipy KS (asymptotic) | 3.0 | 4.9 | 5.0 | 4.8 |
| Drift, continuous | scipy Anderson-Darling | 5.2 | 4.1 | 4.4 | 5.0 |
| Drift, continuous | PSI, simulated null | 5.4 | 5.6 | 5.1 | 5.5 |
| Drift, continuous | PSI ≥ 0.1 and simulated null | 5.4 | 5.6 | 5.1 | 0.0 |
| Drift, continuous | KS, permutation p | 3.0 | 3.5 | 3.9 | 4.8 |
| Drift, 5-point | PSI ≥ 0.1 | 73.7 | 19.8 | 0.0 | 0.0 |
| Drift, 5-point | PSI ≥ 0.25 | 39.1 | 1.2 | 0.0 | 0.0 |
| Drift, 5-point | scipy KS (default) | 0.3 | 0.2 | 0.4 | 0.6 |
| Drift, 5-point | scipy KS (asymptotic) | 0.3 | 0.7 | 0.7 | 0.6 |
| Drift, 5-point | scipy Anderson-Darling | 8.7 | 8.3 | 8.1 | 8.3 |
| Drift, 5-point | PSI, simulated null | 4.9 | 4.1 | 3.9 | 4.7 |
| Drift, 5-point | PSI ≥ 0.1 and simulated null | 4.9 | 4.1 | 0.0 | 0.0 |
| Drift, 5-point | KS, permutation p | 2.9 | 3.3 | 3.5 | 4.3 |
| Calibration | ECE ≥ 0.05 | 99.7 | 92.6 | 36.5 | 0.2 |
| Calibration | ECE ≥ 0.10 | 83.6 | 17.6 | 0.1 | 0.0 |
| Calibration | ECE, resampling test | 5.5 | 4.6 | 4.2 | 5.0 |
| Calibration | ECE test, equal-mass bins | 5.7 | 5.1 | 4.7 | 5.0 |
| Calibration, verbalized | ECE ≥ 0.05 | 98.9 | 83.6 | 22.4 | 0.0 |
| Calibration, verbalized | ECE ≥ 0.10 | 74.4 | 9.1 | 0.0 | 0.0 |
| Calibration, verbalized | ECE, resampling test | 5.2 | 3.5 | 4.9 | 4.1 |
| Calibration, verbalized | ECE test, equal-mass bins | 5.3 | 3.6 | 4.9 | 4.1 |
| Subgroup gap | raw gap ≥ 0.05 | 97.8 | 94.6 | 90.9 | 51.1 |
| Subgroup gap | raw gap ≥ 0.10 | 97.7 | 81.1 | 46.4 | 2.0 |
| Subgroup gap | pairwise z, uncorrected | 16.4 | 21.6 | 22.7 | 22.3 |
| Subgroup gap | max-gap permutation test | 4.5 | 3.1 | 4.4 | 3.5 |

**Detection rate (%) of a planted problem: a 0.2 SD shift, a 0.05 overconfidence gap, one group 0.1 less accurate. 1,000 seeds per cell**

| Test (effect) | Rule | n = 30 | n = 100 | n = 300 | n = 1000 |
|---|---|---|---|---|---|
| Drift, continuous (0.2) | PSI ≥ 0.1 | 99.9 | 91.0 | 46.8 | 2.3 |
| Drift, continuous (0.2) | PSI ≥ 0.25 | 96.4 | 36.1 | 0.3 | 0.0 |
| Drift, continuous (0.2) | scipy KS (default) | 6.7 | 19.4 | 53.8 | 97.4 |
| Drift, continuous (0.2) | scipy KS (asymptotic) | 6.7 | 24.2 | 57.6 | 97.4 |
| Drift, continuous (0.2) | scipy Anderson-Darling | 11.0 | 27.6 | 64.8 | 99.2 |
| Drift, continuous (0.2) | PSI, simulated null | 8.2 | 11.0 | 33.5 | 90.5 |
| Drift, continuous (0.2) | PSI ≥ 0.1 and simulated null | 8.2 | 11.0 | 33.5 | 2.3 |
| Drift, continuous (0.2) | KS, permutation p | 6.7 | 20.4 | 54.1 | 97.4 |
| Drift, 5-point (0.2) | PSI ≥ 0.1 | 75.8 | 42.6 | 11.7 | 0.2 |
| Drift, 5-point (0.2) | PSI ≥ 0.25 | 45.0 | 5.1 | 0.0 | 0.0 |
| Drift, 5-point (0.2) | scipy KS (default) | 1.3 | 4.6 | 23.8 | 84.4 |
| Drift, 5-point (0.2) | scipy KS (asymptotic) | 1.3 | 6.8 | 27.0 | 84.4 |
| Drift, 5-point (0.2) | scipy Anderson-Darling | 17.1 | 34.6 | 71.8 | 98.9 |
| Drift, 5-point (0.2) | PSI, simulated null | 5.7 | 9.5 | 45.6 | 95.7 |
| Drift, 5-point (0.2) | PSI ≥ 0.1 and simulated null | 5.7 | 9.5 | 11.7 | 0.2 |
| Drift, 5-point (0.2) | KS, permutation p | 6.4 | 17.1 | 50.7 | 97.1 |
| Calibration (0.05) | ECE ≥ 0.05 | 99.7 | 97.6 | 83.2 | 65.9 |
| Calibration (0.05) | ECE ≥ 0.10 | 89.1 | 41.4 | 4.7 | 0.0 |
| Calibration (0.05) | ECE, resampling test | 13.6 | 21.4 | 45.2 | 92.5 |
| Calibration (0.05) | ECE test, equal-mass bins | 16.7 | 21.9 | 38.2 | 85.1 |
| Calibration, verbalized (0.05) | ECE ≥ 0.05 | 98.8 | 90.6 | 73.2 | 58.2 |
| Calibration, verbalized (0.05) | ECE ≥ 0.10 | 81.5 | 31.6 | 3.8 | 0.0 |
| Calibration, verbalized (0.05) | ECE, resampling test | 11.7 | 20.1 | 44.6 | 94.2 |
| Calibration, verbalized (0.05) | ECE test, equal-mass bins | 11.4 | 20.1 | 44.6 | 94.2 |
| Subgroup gap (0.1) | raw gap ≥ 0.05 | 98.8 | 96.6 | 97.2 | 98.1 |
| Subgroup gap (0.1) | raw gap ≥ 0.10 | 98.4 | 88.4 | 79.0 | 72.1 |
| Subgroup gap (0.1) | pairwise z, uncorrected | 18.1 | 31.4 | 55.4 | 90.9 |
| Subgroup gap (0.1) | max-gap permutation test | 3.4 | 8.6 | 26.8 | 74.3 |

**Smallest effect detected with 80% power at alpha 0.05 (bisection, 400 replicates per step)**

| Test | Effect unit | n = 30 | n = 100 | n = 300 | n = 1000 |
|---|---|---|---|---|---|
| KS drift, continuous | SD | 0.90 | 0.48 | 0.27 | 0.16 |
| KS drift, 5-point | latent SD | 0.95 | 0.50 | 0.28 | 0.16 |
| PSI ≥ 0.1 and test, continuous | SD | 1.23 | 0.57 | 0.33 | 0.34 |
| PSI test, continuous | SD | 1.19 | 0.59 | 0.34 | 0.18 |
| ECE test | overconfidence gap | 0.23 | 0.13 | 0.08 | 0.04 |
| ECE test, verbalized | overconfidence gap | 0.24 | 0.13 | 0.08 | 0.04 |
| Max-gap test, 4 groups | accuracy drop | 0.66 | 0.36 | 0.20 | 0.11 |

**GSM8K test sets of 100 items flagged as contaminated (%), clean and with 1% planted copies of train items, 500 draws per cell**

| Format: method | clean | clean, 5 reused items removed | verbatim | 10% words replaced | 20% words replaced | numbers changed | sentences reordered |
|---|---|---|---|---|---|---|---|
| raw: 13-gram, any match | 20.8 | 8.8 | 100.0 | 85.0 | 39.2 | 80.8 | 94.6 |
| raw: n-gram coverage, filtered | 6.4 | 0.0 | 100.0 | 31.0 | 6.4 | 44.4 | 77.6 |
| raw: + aligned coverage, level 0.8 | 8.8 | 0.0 | 100.0 | 96.4 | 7.0 | 92.4 | 100.0 |
| raw: + aligned coverage, level 0.6 | 19.8 | 0.0 | 100.0 | 100.0 | 96.0 | 100.0 | 100.0 |
| template: 13-gram, any match | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| template: n-gram coverage, filtered | 0.0 | 0.0 | 100.0 | 61.4 | 5.0 | 81.0 | 51.0 |
| template: + aligned coverage, level 0.8 | 0.0 | 0.0 | 100.0 | 96.4 | 1.2 | 92.0 | 100.0 |
| template: + aligned coverage, level 0.6 | 25.2 | 0.0 | 100.0 | 100.0 | 96.6 | 100.0 | 100.0 |

**Item level: clean GSM8K test items called copies (%) and planted copies found at the method's level (%)**

| Format: method | clean called copy | verbatim | 10% words replaced | 20% words replaced | numbers changed | sentences reordered |
|---|---|---|---|---|---|---|
| raw: 13-gram, any match | 0.23 | 100.0 | 79.0 | 29.7 | 74.8 | 92.0 |
| raw: n-gram coverage, filtered | 0.08 | 100.0 | 22.3 | 0.3 | 39.8 | 72.0 |
| raw: + aligned coverage, level 0.8 | 0.08 | 100.0 | 95.0 | 2.2 | 91.2 | 100.0 |
| raw: + aligned coverage, level 0.6 | 0.23 | 100.0 | 100.0 | 95.2 | 99.8 | 100.0 |
| template: 13-gram, any match | 100.00 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| template: n-gram coverage, filtered | 0.00 | 100.0 | 57.0 | 4.8 | 79.2 | 49.3 |
| template: + aligned coverage, level 0.8 | 0.00 | 100.0 | 96.0 | 2.2 | 91.0 | 100.0 |
| template: + aligned coverage, level 0.6 | 0.30 | 100.0 | 100.0 | 94.7 | 99.8 | 100.0 |

**Claim verifier, random subsets of n items (200 per cell, pooled over models and sets): findings rated medium or high (%) and agreement with the full-data verdict (%)**

| Finding | n | fires, 0.2.0 | fires, fixed | agrees, 0.2.0 | agrees, fixed |
|---|---|---|---|---|---|
| Subgroup gap, none in full data | 30 | 97.4 | 2.5 | 2.6 | 97.5 |
| Subgroup gap, none in full data | 100 | 89.5 | 7.1 | 10.5 | 92.9 |
| Subgroup gap, none in full data | 300 | 61.3 | 7.9 | 38.8 | 92.1 |
| Subgroup gap, present in full data | 30 | 94.4 | 14.6 | 94.4 | 14.6 |
| Subgroup gap, present in full data | 100 | 94.0 | 46.5 | 94.0 | 46.5 |
| Subgroup gap, present in full data | 300 | 97.2 | 84.8 | 97.2 | 84.8 |
| Calibration, low in full data | 30 | 60.0 | 9.7 | 40.0 | 90.3 |
| Calibration, low in full data | 100 | 33.5 | 4.7 | 66.5 | 95.3 |
| Calibration, low in full data | 300 | 20.3 | 0.5 | 79.7 | 99.5 |
| Calibration, medium+ in full data | 30 | 99.8 | 92.9 | 99.8 | 92.9 |
| Calibration, medium+ in full data | 100 | 100.0 | 99.1 | 100.0 | 99.1 |
| Calibration, medium+ in full data | 300 | 100.0 | 100.0 | 100.0 | 100.0 |
| PSI, same-source halves | 30 | 99.8 | 4.8 |  |  |
| PSI, same-source halves | 100 | 92.5 | 5.0 |  |  |
| PSI, same-source halves | 300 | 29.5 | 4.8 |  |  |
| KS, same-source halves | 30 | 4.0 | 4.0 |  |  |
| KS, same-source halves | 100 | 3.4 | 3.6 |  |  |
| KS, same-source halves | 300 | 4.1 | 3.9 |  |  |

**Claim verifier on SciFact (339 pairs), 3 seeds: mean accuracy and kappa, ECE range, largest ECE p-value, severities, and KS D of confidence from MNLI matched**

| Model | accuracy | kappa | ECE | max p | calibration | confident errors | KS D |
|---|---|---|---|---|---|---|---|
| roberta | 0.602 | 0.40 | 0.19-0.19 | 0.001 | medium | high | 0.59-0.59 |
| sft | 0.642 | 0.45 | 0.19-0.21 | 0.001 | medium | high | 0.36-0.40 |
| sft_dpo | 0.629 | 0.44 | 0.24-0.28 | 0.001 | high/medium | high | 0.13-0.17 |
| sft_dpo_lr5e-6 | 0.658 | 0.48 | 0.17-0.19 | 0.001 | medium | high | 0.39-0.42 |

**Coverage (%) of 95% kappa intervals. Top: clustered data, clusters of 10 items, iid against cluster BCa bootstrap, 1,000 data sets per cell. Bottom: unclustered data, BCa, 2,000 data sets per cell (1,000 at n=1000)**

| Clusters or setting | iid BCa | cluster BCa |
|---|---|---|
| 5 | 71.8 | 90.4 |
| 10 | 69.4 | 93.3 |
| 30 | 72.8 | 95.6 |
| 100 | 70.2 | 94.1 |
| 3 classes, balanced, n=30 | 95.3 |  |
| 3 classes, balanced, n=100 | 94.9 |  |
| 3 classes, balanced, n=1000 | 94.0 |  |
| binary, prevalence 0.1, n=30 | 88.4 |  |
| binary, prevalence 0.1, n=100 | 97.2 |  |
| binary, prevalence 0.1, n=1000 | 95.3 |  |
| binary, kappa 0.9, n=30 | 99.0 |  |
| binary, kappa 0.9, n=100 | 95.5 |  |
| binary, kappa 0.9, n=1000 | 95.5 |  |

**Full audit of 14 tests: audits with at least one false alarm (%), mean false alarms per audit, and detection of the one planted problem (%). 1,000 seeds per cell**

| Scenario | Rule | n | any false alarm | mean false | detected |
|---|---|---|---|---|---|
| clean | thresholds | 30 | 100.0 [99.6, 100.0] | 7.27 |  |
| clean | thresholds | 100 | 100.0 [99.6, 100.0] | 5.12 |  |
| clean | thresholds | 300 | 95.6 [94.1, 96.7] | 1.70 |  |
| clean | thresholds | 1000 | 60.1 [57.0, 63.1] | 0.69 |  |
| clean | tests, uncorrected | 30 | 39.8 [36.8, 42.9] | 0.56 |  |
| clean | tests, uncorrected | 100 | 37.3 [34.4, 40.3] | 0.53 |  |
| clean | tests, uncorrected | 300 | 35.7 [32.8, 38.7] | 0.48 |  |
| clean | tests, uncorrected | 1000 | 32.8 [30.0, 35.8] | 0.39 |  |
| clean | tests, Holm | 30 | 3.0 [2.1, 4.3] | 0.05 |  |
| clean | tests, Holm | 100 | 3.4 [2.4, 4.7] | 0.06 |  |
| clean | tests, Holm | 300 | 4.8 [3.6, 6.3] | 0.07 |  |
| clean | tests, Holm | 1000 | 5.4 [4.2, 7.0] | 0.05 |  |
| clean | report | 30 | 39.8 [36.8, 42.9] | 0.56 |  |
| clean | report | 100 | 37.3 [34.4, 40.3] | 0.53 |  |
| clean | report | 300 | 30.7 [27.9, 33.6] | 0.41 |  |
| clean | report | 1000 | 9.6 [7.9, 11.6] | 0.10 |  |
| clean | report, family_alpha 0.05 | 30 | 3.0 [2.1, 4.3] | 0.04 |  |
| clean | report, family_alpha 0.05 | 100 | 3.4 [2.4, 4.7] | 0.05 |  |
| clean | report, family_alpha 0.05 | 300 | 4.8 [3.6, 6.3] | 0.06 |  |
| clean | report, family_alpha 0.05 | 1000 | 0.8 [0.4, 1.6] | 0.01 |  |
| drift | thresholds | 30 | 100.0 [99.6, 100.0] | 6.25 | 100.0 |
| drift | thresholds | 100 | 100.0 [99.6, 100.0] | 4.33 | 99.9 |
| drift | thresholds | 300 | 95.3 [93.8, 96.4] | 1.61 | 99.7 |
| drift | thresholds | 1000 | 58.2 [55.1, 61.2] | 0.64 | 100.0 |
| drift | tests, uncorrected | 30 | 35.9 [33.0, 38.9] | 0.47 | 37.1 |
| drift | tests, uncorrected | 100 | 37.2 [34.3, 40.2] | 0.52 | 86.9 |
| drift | tests, uncorrected | 300 | 34.0 [31.1, 37.0] | 0.44 | 99.7 |
| drift | tests, uncorrected | 1000 | 29.1 [26.4, 32.0] | 0.33 | 100.0 |
| drift | tests, Holm | 30 | 2.4 [1.6, 3.5] | 0.04 | 9.9 |
| drift | tests, Holm | 100 | 4.0 [3.0, 5.4] | 0.07 | 58.2 |
| drift | tests, Holm | 300 | 4.2 [3.1, 5.6] | 0.06 | 99.3 |
| drift | tests, Holm | 1000 | 4.3 [3.2, 5.7] | 0.04 | 100.0 |
| drift | report | 30 | 35.9 [33.0, 38.9] | 0.47 | 37.1 |
| drift | report | 100 | 37.2 [34.3, 40.2] | 0.52 | 86.9 |
| drift | report | 300 | 28.2 [25.5, 31.1] | 0.35 | 99.7 |
| drift | report | 1000 | 8.9 [7.3, 10.8] | 0.09 | 100.0 |
| drift | report, family_alpha 0.05 | 30 | 2.4 [1.6, 3.5] | 0.03 | 9.9 |
| drift | report, family_alpha 0.05 | 100 | 4.0 [3.0, 5.4] | 0.07 | 58.2 |
| drift | report, family_alpha 0.05 | 300 | 4.2 [3.1, 5.6] | 0.05 | 99.3 |
| drift | report, family_alpha 0.05 | 1000 | 1.3 [0.8, 2.2] | 0.01 | 100.0 |
| calibration | thresholds | 30 | 100.0 [99.6, 100.0] | 6.29 | 99.9 |
| calibration | thresholds | 100 | 100.0 [99.6, 100.0] | 4.33 | 99.3 |
| calibration | thresholds | 300 | 93.7 [92.0, 95.0] | 1.37 | 99.6 |
| calibration | thresholds | 1000 | 59.3 [56.2, 62.3] | 0.69 | 100.0 |
| calibration | tests, uncorrected | 30 | 37.3 [34.4, 40.3] | 0.51 | 27.1 |
| calibration | tests, uncorrected | 100 | 40.3 [37.3, 43.4] | 0.55 | 59.1 |
| calibration | tests, uncorrected | 300 | 35.5 [32.6, 38.5] | 0.47 | 95.8 |
| calibration | tests, uncorrected | 1000 | 29.3 [26.6, 32.2] | 0.34 | 100.0 |
| calibration | tests, Holm | 30 | 1.6 [1.0, 2.6] | 0.03 | 10.1 |
| calibration | tests, Holm | 100 | 3.1 [2.2, 4.4] | 0.06 | 34.6 |
| calibration | tests, Holm | 300 | 4.1 [3.0, 5.5] | 0.06 | 86.2 |
| calibration | tests, Holm | 1000 | 4.1 [3.0, 5.5] | 0.04 | 100.0 |
| calibration | report | 30 | 37.3 [34.4, 40.3] | 0.51 | 27.1 |
| calibration | report | 100 | 40.3 [37.3, 43.4] | 0.55 | 59.1 |
| calibration | report | 300 | 30.0 [27.2, 32.9] | 0.39 | 95.8 |
| calibration | report | 1000 | 4.8 [3.6, 6.3] | 0.05 | 100.0 |
| calibration | report, family_alpha 0.05 | 30 | 1.6 [1.0, 2.6] | 0.02 | 10.1 |
| calibration | report, family_alpha 0.05 | 100 | 3.1 [2.2, 4.4] | 0.05 | 34.6 |
| calibration | report, family_alpha 0.05 | 300 | 4.1 [3.0, 5.5] | 0.06 | 86.2 |
| calibration | report, family_alpha 0.05 | 1000 | 0.3 [0.1, 0.9] | 0.00 | 100.0 |

**Real verifier predictions (4 models, 3 seeds): flag rate (%) by control. Where the problem is none, every flag is a false alarm. 2,000 draws per cell**

| Control | Problem in full data | Rule | n = 30 | n = 100 | n = 300 | n = 1000 |
|---|---|---|---|---|---|---|
| Drift: two random halves of MNLI | none | PSI ≥ 0.1 | 99.9 | 85.2 | 10.1 | 0.0 |
| Drift: two random halves of MNLI | none | PSI ≥ 0.25 | 94.2 | 23.7 | 0.0 | 0.0 |
| Drift: two random halves of MNLI | none | scipy KS (default) | 2.9 | 3.3 | 3.9 | 5.1 |
| Drift: two random halves of MNLI | none | PSI, simulated null | 5.2 | 5.2 | 4.9 | 4.1 |
| Drift: two random halves of MNLI | none | PSI ≥ 0.1 and simulated null | 5.2 | 5.2 | 4.9 | 0.0 |
| Drift: two random halves of MNLI | none | KS, permutation p | 2.9 | 3.8 | 4.2 | 5.1 |
| Drift: two random halves of MNLI | none | KS, permutation p and D ≥ 0.1 | 2.9 | 3.8 | 4.2 | 0.0 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | PSI ≥ 0.1 | 99.9 | 86.0 | 11.3 | 0.0 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | PSI ≥ 0.25 | 95.4 | 24.1 | 0.0 | 0.0 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | scipy KS (default) | 4.0 | 4.9 | 7.2 | 12.5 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | PSI, simulated null | 5.5 | 5.8 | 6.3 | 8.6 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | PSI ≥ 0.1 and simulated null | 5.5 | 5.8 | 6.3 | 0.0 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | KS, permutation p | 4.0 | 5.3 | 7.6 | 12.5 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | KS, permutation p and D ≥ 0.1 | 4.0 | 5.3 | 7.6 | 0.1 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | PSI ≥ 0.1 | 100.0 | 99.4 | 97.5 | 94.2 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | PSI ≥ 0.25 | 99.6 | 91.1 | 78.6 | 74.3 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | scipy KS (default) | 74.6 | 84.0 | 92.8 | 100.0 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | PSI, simulated null | 61.4 | 82.3 | 95.5 | 100.0 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | PSI ≥ 0.1 and simulated null | 61.4 | 82.3 | 95.5 | 94.2 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | KS, permutation p | 74.6 | 84.5 | 92.9 | 100.0 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | KS, permutation p and D ≥ 0.1 | 74.6 | 84.5 | 92.9 | 92.0 |
| Calibration: outcomes drawn from confidence | none | ECE ≥ 0.05 | 87.6 | 58.0 | 9.2 | 0.0 |
| Calibration: outcomes drawn from confidence | none | ECE ≥ 0.10 | 36.0 | 3.9 | 0.0 | 0.0 |
| Calibration: outcomes drawn from confidence | none | ECE, resampling test | 5.1 | 4.9 | 4.7 | 5.9 |
| Calibration: outcomes drawn from confidence | none | report, medium or high | 0.1 | 0.0 | 0.0 | 0.0 |
| Calibration: isotonic fit outside the draw | residual only | ECE ≥ 0.05 | 98.2 | 82.0 | 23.6 | 0.5 |
| Calibration: isotonic fit outside the draw | residual only | ECE ≥ 0.10 | 68.2 | 10.3 | 0.1 | 0.0 |
| Calibration: isotonic fit outside the draw | residual only | ECE, resampling test | 5.1 | 5.8 | 6.0 | 7.4 |
| Calibration: isotonic fit outside the draw | residual only | report, medium or high | 1.2 | 0.1 | 0.0 | 0.0 |
| Calibration: raw MNLI confidence | real, ECE 0.03-0.28 | ECE ≥ 0.05 | 95.9 | 91.8 | 85.0 | 75.4 |
| Calibration: raw MNLI confidence | real, ECE 0.03-0.28 | ECE ≥ 0.10 | 68.0 | 51.9 | 39.8 | 28.5 |
| Calibration: raw MNLI confidence | real, ECE 0.03-0.28 | ECE, resampling test | 52.9 | 75.6 | 92.2 | 99.9 |
| Calibration: raw MNLI confidence | real, ECE 0.03-0.28 | report, medium or high | 25.8 | 28.2 | 26.3 | 26.2 |
| Subgroup: MNLI genres shuffled | none | raw gap ≥ 0.05 | 98.0 | 99.5 | 92.5 | 62.5 |
| Subgroup: MNLI genres shuffled | none | raw gap ≥ 0.10 | 97.2 | 89.8 | 55.8 | 7.0 |
| Subgroup: MNLI genres shuffled | none | pairwise z, uncorrected | 18.3 | 28.7 | 28.0 | 27.5 |
| Subgroup: MNLI genres shuffled | none | max-gap permutation test | 2.5 | 5.1 | 5.1 | 4.7 |
| Subgroup: MNLI genres | small, gap 0.02-0.07 | raw gap ≥ 0.05 | 98.3 | 99.2 | 95.8 | 81.2 |
| Subgroup: MNLI genres | small, gap 0.02-0.07 | raw gap ≥ 0.10 | 97.2 | 89.6 | 62.8 | 19.8 |
| Subgroup: MNLI genres | small, gap 0.02-0.07 | pairwise z, uncorrected | 17.8 | 29.5 | 37.4 | 51.3 |
| Subgroup: MNLI genres | small, gap 0.02-0.07 | max-gap permutation test | 2.4 | 5.3 | 8.6 | 17.5 |
| Subgroup: HANS heuristics | real, gap 0.14-0.37 | raw gap ≥ 0.05 | 98.7 | 98.2 | 99.4 | 100.0 |
| Subgroup: HANS heuristics | real, gap 0.14-0.37 | raw gap ≥ 0.10 | 95.0 | 92.8 | 96.1 | 99.1 |
| Subgroup: HANS heuristics | real, gap 0.14-0.37 | pairwise z, uncorrected | 35.1 | 61.0 | 89.4 | 99.8 |
| Subgroup: HANS heuristics | real, gap 0.14-0.37 | max-gap permutation test | 16.0 | 47.0 | 81.8 | 99.6 |

**ECE test on real MNLI confidences: rejection rate (%) at three levels and a Kolmogorov-Smirnov test of p-value uniformity**

| Design | n | draws | at 0.01 | at 0.05 | at 0.10 | uniform p |
|---|---|---|---|---|---|---|
| fresh outcomes from confidence (exact null) | 100 | 20,000 | 1.07 | 4.90 | 9.83 | 0.2 |
| fresh outcomes from confidence (exact null) | 1000 | 20,000 | 1.00 | 4.96 | 10.08 | 0.36 |
| fixed calibrated pool of 4,900 | 100 | 20,000 | 0.78 | 4.25 | 9.00 | 8.3e-05 |
| fixed calibrated pool of 4,900 | 1000 | 20,000 | 0.68 | 3.58 | 7.79 | 8.8e-28 |
| fixed calibrated pool of 9,800 | 100 | 20,000 | 1.07 | 5.25 | 10.12 | 0.27 |
| fixed calibrated pool of 9,800 | 1000 | 20,000 | 0.93 | 4.86 | 9.74 | 0.037 |
| real outcomes, isotonic fit outside the draw | 100 | 20,000 | 1.27 | 5.85 | 11.15 | 2.2e-05 |
| real outcomes, isotonic fit outside the draw | 1000 | 20,000 | 2.15 | 8.26 | 14.75 | 1.1e-105 |
