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
| Calibration | calibration test (ECE and Spiegelhalter) | 5.5 | 5.3 | 4.8 | 5.4 |
| Calibration | ECE test alone | 5.5 | 4.6 | 4.2 | 5.0 |
| Calibration | ECE test, equal-mass bins | 5.0 | 6.2 | 5.6 | 6.2 |
| Calibration, verbalized | ECE ≥ 0.05 | 98.9 | 83.6 | 22.4 | 0.0 |
| Calibration, verbalized | ECE ≥ 0.10 | 74.4 | 9.1 | 0.0 | 0.0 |
| Calibration, verbalized | calibration test (ECE and Spiegelhalter) | 5.9 | 3.9 | 4.1 | 4.5 |
| Calibration, verbalized | ECE test alone | 5.2 | 3.5 | 4.9 | 4.1 |
| Calibration, verbalized | ECE test, equal-mass bins | 6.1 | 3.9 | 4.1 | 4.5 |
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
| Calibration (0.05) | calibration test (ECE and Spiegelhalter) | 16.5 | 32.2 | 65.5 | 98.7 |
| Calibration (0.05) | ECE test alone | 13.6 | 21.4 | 45.2 | 92.5 |
| Calibration (0.05) | ECE test, equal-mass bins | 18.0 | 33.9 | 65.6 | 98.6 |
| Calibration, verbalized (0.05) | ECE ≥ 0.05 | 98.8 | 90.6 | 73.2 | 58.2 |
| Calibration, verbalized (0.05) | ECE ≥ 0.10 | 81.5 | 31.6 | 3.8 | 0.0 |
| Calibration, verbalized (0.05) | calibration test (ECE and Spiegelhalter) | 15.8 | 28.9 | 61.9 | 97.7 |
| Calibration, verbalized (0.05) | ECE test alone | 11.7 | 20.1 | 44.6 | 94.2 |
| Calibration, verbalized (0.05) | ECE test, equal-mass bins | 15.7 | 28.9 | 61.9 | 97.7 |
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
| Calibration test | overconfidence gap | 0.20 | 0.11 | 0.06 | 0.03 |
| Calibration test, verbalized | overconfidence gap | 0.21 | 0.11 | 0.06 | 0.04 |
| Max-gap test, 4 groups | accuracy drop | 0.66 | 0.36 | 0.20 | 0.11 |
| calibration/defacto_ece_only |  | 0.24 | 0.13 | 0.08 | 0.04 |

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

**Coverage (%) of 95% kappa intervals. Clustered data: clusters of 10 items, 1,000 data sets per cell. Unclustered data: 2,000 data sets per cell (1,000 at n=1000). The default interval is the Dirichlet posterior without clusters and the cluster BCa bootstrap with them**

| Setting | default, no clusters | BCa, no clusters | cluster BCa |
|---|---|---|---|
| 5 clusters | 70.0 | 71.8 | 90.4 |
| 10 clusters | 68.0 | 69.4 | 93.3 |
| 30 clusters | 73.2 | 72.8 | 95.6 |
| 100 clusters | 69.9 | 70.2 | 94.1 |
| 3 classes, balanced, n=30 | 94.1 | 95.3 |  |
| 3 classes, balanced, n=100 | 94.9 | 94.9 |  |
| 3 classes, balanced, n=1000 | 94.0 | 94.0 |  |
| binary, prevalence 0.1, n=30 | 94.0 | 88.4 |  |
| binary, prevalence 0.1, n=100 | 95.0 | 97.2 |  |
| binary, prevalence 0.1, n=1000 | 95.0 | 95.3 |  |
| binary, prevalence 0.05, n=30 | 93.6 | 66.6 |  |
| binary, prevalence 0.05, n=100 | 93.9 | 96.0 |  |
| binary, prevalence 0.05, n=1000 | 96.4 | 96.8 |  |
| binary, kappa 0.9, n=30 | 93.3 | 99.0 |  |
| binary, kappa 0.9, n=100 | 95.2 | 95.5 |  |
| binary, kappa 0.9, n=1000 | 95.6 | 95.5 |  |

**Full audit of 14 tests: audits with at least one false alarm (%), mean false alarms per audit, and detection of the one planted problem (%). 1,000 seeds per cell**

| Scenario | Rule | n | any false alarm | mean false | detected |
|---|---|---|---|---|---|
| clean | thresholds | 30 | 100.0 [99.6, 100.0] | 7.27 |  |
| clean | thresholds | 100 | 100.0 [99.6, 100.0] | 5.12 |  |
| clean | thresholds | 300 | 95.6 [94.1, 96.7] | 1.70 |  |
| clean | thresholds | 1000 | 60.1 [57.0, 63.1] | 0.69 |  |
| clean | tests, uncorrected | 30 | 39.2 [36.2, 42.3] | 0.56 |  |
| clean | tests, uncorrected | 100 | 36.9 [34.0, 39.9] | 0.53 |  |
| clean | tests, uncorrected | 300 | 36.1 [33.2, 39.1] | 0.49 |  |
| clean | tests, uncorrected | 1000 | 32.6 [29.8, 35.6] | 0.39 |  |
| clean | tests, Holm | 30 | 3.0 [2.1, 4.3] | 0.05 |  |
| clean | tests, Holm | 100 | 3.2 [2.3, 4.5] | 0.06 |  |
| clean | tests, Holm | 300 | 4.8 [3.6, 6.3] | 0.07 |  |
| clean | tests, Holm | 1000 | 5.3 [4.1, 6.9] | 0.05 |  |
| clean | report | 30 | 39.2 [36.2, 42.3] | 0.56 |  |
| clean | report | 100 | 36.9 [34.0, 39.9] | 0.53 |  |
| clean | report | 300 | 31.1 [28.3, 34.0] | 0.41 |  |
| clean | report | 1000 | 9.2 [7.6, 11.2] | 0.09 |  |
| clean | report, family_alpha 0.05 | 30 | 3.0 [2.1, 4.3] | 0.04 |  |
| clean | report, family_alpha 0.05 | 100 | 3.2 [2.3, 4.5] | 0.05 |  |
| clean | report, family_alpha 0.05 | 300 | 4.8 [3.6, 6.3] | 0.06 |  |
| clean | report, family_alpha 0.05 | 1000 | 0.7 [0.3, 1.4] | 0.01 |  |
| drift | thresholds | 30 | 100.0 [99.6, 100.0] | 6.25 | 100.0 |
| drift | thresholds | 100 | 100.0 [99.6, 100.0] | 4.33 | 99.9 |
| drift | thresholds | 300 | 95.3 [93.8, 96.4] | 1.61 | 99.7 |
| drift | thresholds | 1000 | 58.2 [55.1, 61.2] | 0.64 | 100.0 |
| drift | tests, uncorrected | 30 | 35.9 [33.0, 38.9] | 0.47 | 37.1 |
| drift | tests, uncorrected | 100 | 37.7 [34.7, 40.7] | 0.53 | 86.9 |
| drift | tests, uncorrected | 300 | 33.9 [31.0, 36.9] | 0.43 | 99.7 |
| drift | tests, uncorrected | 1000 | 29.4 [26.7, 32.3] | 0.34 | 100.0 |
| drift | tests, Holm | 30 | 1.9 [1.2, 2.9] | 0.03 | 9.9 |
| drift | tests, Holm | 100 | 4.2 [3.1, 5.6] | 0.07 | 58.2 |
| drift | tests, Holm | 300 | 4.3 [3.2, 5.7] | 0.06 | 99.3 |
| drift | tests, Holm | 1000 | 4.0 [3.0, 5.4] | 0.04 | 100.0 |
| drift | report | 30 | 35.9 [33.0, 38.9] | 0.47 | 37.1 |
| drift | report | 100 | 37.7 [34.7, 40.7] | 0.53 | 86.9 |
| drift | report | 300 | 27.8 [25.1, 30.7] | 0.35 | 99.7 |
| drift | report | 1000 | 9.1 [7.5, 11.0] | 0.09 | 100.0 |
| drift | report, family_alpha 0.05 | 30 | 1.9 [1.2, 2.9] | 0.02 | 9.9 |
| drift | report, family_alpha 0.05 | 100 | 4.2 [3.1, 5.6] | 0.07 | 58.2 |
| drift | report, family_alpha 0.05 | 300 | 4.3 [3.2, 5.7] | 0.06 | 99.3 |
| drift | report, family_alpha 0.05 | 1000 | 1.0 [0.5, 1.8] | 0.01 | 100.0 |
| calibration | thresholds | 30 | 100.0 [99.6, 100.0] | 6.29 | 99.9 |
| calibration | thresholds | 100 | 100.0 [99.6, 100.0] | 4.33 | 99.3 |
| calibration | thresholds | 300 | 93.7 [92.0, 95.0] | 1.37 | 99.6 |
| calibration | thresholds | 1000 | 59.3 [56.2, 62.3] | 0.69 | 100.0 |
| calibration | tests, uncorrected | 30 | 37.3 [34.4, 40.3] | 0.51 | 35.9 |
| calibration | tests, uncorrected | 100 | 40.3 [37.3, 43.4] | 0.55 | 76.3 |
| calibration | tests, uncorrected | 300 | 35.5 [32.6, 38.5] | 0.47 | 99.5 |
| calibration | tests, uncorrected | 1000 | 29.3 [26.6, 32.2] | 0.34 | 100.0 |
| calibration | tests, Holm | 30 | 1.6 [1.0, 2.6] | 0.03 | 16.2 |
| calibration | tests, Holm | 100 | 3.1 [2.2, 4.4] | 0.06 | 54.9 |
| calibration | tests, Holm | 300 | 4.1 [3.0, 5.5] | 0.06 | 96.2 |
| calibration | tests, Holm | 1000 | 4.1 [3.0, 5.5] | 0.04 | 100.0 |
| calibration | report | 30 | 37.3 [34.4, 40.3] | 0.51 | 35.9 |
| calibration | report | 100 | 40.3 [37.3, 43.4] | 0.55 | 76.3 |
| calibration | report | 300 | 30.0 [27.2, 32.9] | 0.39 | 99.5 |
| calibration | report | 1000 | 4.8 [3.6, 6.3] | 0.05 | 100.0 |
| calibration | report, family_alpha 0.05 | 30 | 1.6 [1.0, 2.6] | 0.02 | 16.2 |
| calibration | report, family_alpha 0.05 | 100 | 3.1 [2.2, 4.4] | 0.05 | 54.9 |
| calibration | report, family_alpha 0.05 | 300 | 4.1 [3.0, 5.5] | 0.06 | 96.2 |
| calibration | report, family_alpha 0.05 | 1000 | 0.3 [0.1, 0.9] | 0.00 | 100.0 |

**Real verifier predictions (4 models, 3 seeds): flag rate (%) by control. Where the problem is none, every flag is a false alarm. 1,000 draws per cell**

| Control | Problem in full data | Rule | n = 30 | n = 100 | n = 300 | n = 1000 |
|---|---|---|---|---|---|---|
| Drift: two random halves of MNLI | none | PSI ≥ 0.1 | 99.8 | 84.2 | 11.2 | 0.0 |
| Drift: two random halves of MNLI | none | PSI ≥ 0.25 | 93.9 | 23.7 | 0.0 | 0.0 |
| Drift: two random halves of MNLI | none | scipy KS (default) | 3.5 | 3.4 | 3.8 | 5.2 |
| Drift: two random halves of MNLI | none | PSI, simulated null | 5.0 | 6.0 | 5.2 | 4.1 |
| Drift: two random halves of MNLI | none | PSI ≥ 0.1 and simulated null | 5.0 | 6.0 | 5.2 | 0.0 |
| Drift: two random halves of MNLI | none | KS, permutation p | 3.5 | 4.1 | 4.2 | 5.2 |
| Drift: two random halves of MNLI | none | KS, permutation p and D ≥ 0.1 | 3.5 | 4.1 | 4.2 | 0.0 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | PSI ≥ 0.1 | 99.8 | 85.5 | 11.4 | 0.0 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | PSI ≥ 0.25 | 95.3 | 24.9 | 0.0 | 0.0 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | scipy KS (default) | 4.6 | 5.8 | 7.3 | 13.7 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | PSI, simulated null | 5.1 | 5.8 | 5.4 | 9.5 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | PSI ≥ 0.1 and simulated null | 5.1 | 5.8 | 5.4 | 0.0 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | KS, permutation p | 4.6 | 6.4 | 7.7 | 13.6 |
| Drift: MNLI matched to mismatched | negligible, D 0.01-0.04 | KS, permutation p and D ≥ 0.1 | 4.6 | 6.4 | 7.7 | 0.2 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | PSI ≥ 0.1 | 100.0 | 99.5 | 97.7 | 93.8 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | PSI ≥ 0.25 | 99.9 | 91.7 | 79.5 | 74.0 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | scipy KS (default) | 73.7 | 84.5 | 94.2 | 100.0 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | PSI, simulated null | 59.8 | 82.4 | 95.8 | 100.0 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | PSI ≥ 0.1 and simulated null | 59.8 | 82.4 | 95.8 | 93.8 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | KS, permutation p | 73.7 | 84.7 | 94.2 | 100.0 |
| Drift: MNLI to ANLI R1 | real, D 0.09-0.51 | KS, permutation p and D ≥ 0.1 | 73.7 | 84.7 | 94.2 | 92.5 |
| Calibration: outcomes drawn from confidence | none | ECE ≥ 0.05 | 87.4 | 58.3 | 10.6 | 0.0 |
| Calibration: outcomes drawn from confidence | none | ECE ≥ 0.10 | 36.8 | 4.2 | 0.0 | 0.0 |
| Calibration: outcomes drawn from confidence | none | ECE test alone | 5.2 | 5.3 | 4.5 | 6.6 |
| Calibration: outcomes drawn from confidence | none | calibration test (ECE and Spiegelhalter) | 5.7 | 5.2 | 4.4 | 5.6 |
| Calibration: outcomes drawn from confidence | none | report, medium or high | 0.2 | 0.0 | 0.0 | 0.0 |
| Calibration: isotonic fit outside the draw | residual only | ECE ≥ 0.05 | 98.1 | 82.1 | 22.1 | 0.6 |
| Calibration: isotonic fit outside the draw | residual only | ECE ≥ 0.10 | 69.3 | 10.0 | 0.0 | 0.0 |
| Calibration: isotonic fit outside the draw | residual only | ECE test alone | 5.0 | 5.4 | 5.5 | 8.0 |
| Calibration: isotonic fit outside the draw | residual only | calibration test (ECE and Spiegelhalter) | 5.7 | 5.5 | 5.8 | 8.4 |
| Calibration: isotonic fit outside the draw | residual only | report, medium or high | 0.9 | 0.0 | 0.0 | 0.0 |
| Calibration: raw MNLI confidence | real, ECE 0.03-0.28 | ECE ≥ 0.05 | 96.1 | 92.0 | 84.5 | 76.1 |
| Calibration: raw MNLI confidence | real, ECE 0.03-0.28 | ECE ≥ 0.10 | 69.2 | 51.3 | 39.4 | 29.1 |
| Calibration: raw MNLI confidence | real, ECE 0.03-0.28 | ECE test alone | 54.7 | 77.1 | 91.3 | 99.9 |
| Calibration: raw MNLI confidence | real, ECE 0.03-0.28 | calibration test (ECE and Spiegelhalter) | 58.8 | 83.3 | 94.5 | 100.0 |
| Calibration: raw MNLI confidence | real, ECE 0.03-0.28 | report, medium or high | 27.2 | 28.9 | 27.4 | 27.2 |
| Subgroup: MNLI genres shuffled | none | raw gap ≥ 0.05 | 97.7 | 99.3 | 92.6 | 62.3 |
| Subgroup: MNLI genres shuffled | none | raw gap ≥ 0.10 | 96.9 | 90.3 | 55.5 | 6.5 |
| Subgroup: MNLI genres shuffled | none | pairwise z, uncorrected | 19.2 | 27.4 | 28.4 | 26.1 |
| Subgroup: MNLI genres shuffled | none | max-gap permutation test | 2.1 | 4.1 | 5.2 | 4.5 |
| Subgroup: MNLI genres | small, gap 0.02-0.07 | raw gap ≥ 0.05 | 98.5 | 99.6 | 96.0 | 80.2 |
| Subgroup: MNLI genres | small, gap 0.02-0.07 | raw gap ≥ 0.10 | 97.7 | 89.6 | 63.7 | 20.5 |
| Subgroup: MNLI genres | small, gap 0.02-0.07 | pairwise z, uncorrected | 18.2 | 28.7 | 38.2 | 52.1 |
| Subgroup: MNLI genres | small, gap 0.02-0.07 | max-gap permutation test | 2.8 | 5.1 | 9.1 | 19.0 |
| Subgroup: HANS heuristics | real, gap 0.14-0.37 | raw gap ≥ 0.05 | 98.4 | 98.5 | 99.6 | 100.0 |
| Subgroup: HANS heuristics | real, gap 0.14-0.37 | raw gap ≥ 0.10 | 94.7 | 91.8 | 96.6 | 99.1 |
| Subgroup: HANS heuristics | real, gap 0.14-0.37 | pairwise z, uncorrected | 33.0 | 62.1 | 89.4 | 99.7 |
| Subgroup: HANS heuristics | real, gap 0.14-0.37 | max-gap permutation test | 15.4 | 47.7 | 82.5 | 99.4 |

**Calibration test (ECE and Spiegelhalter) on real MNLI confidences: rejection rate (%) at three levels, a Kolmogorov-Smirnov test of p-value uniformity, and ECE alone at 0.05**

| Design | n | draws | at 0.01 | at 0.05 | at 0.10 | uniform p | ECE alone at 0.05 |
|---|---|---|---|---|---|---|---|
| fresh outcomes from confidence (exact null) | 100 | 20,000 | 1.09 | 5.00 | 10.04 | 0.17 | 4.90 |
| fresh outcomes from confidence (exact null) | 1000 | 20,000 | 1.08 | 5.15 | 10.22 | 0.27 | 4.96 |
| fixed calibrated pool of 4,900 | 100 | 20,000 | 0.71 | 4.12 | 8.82 | 3.4e-05 | 4.25 |
| fixed calibrated pool of 4,900 | 1000 | 20,000 | 0.73 | 3.96 | 8.40 | 1.2e-09 | 3.58 |
| fixed calibrated pool of 9,800 | 100 | 20,000 | 1.05 | 5.05 | 10.17 | 0.38 | 5.25 |
| fixed calibrated pool of 9,800 | 1000 | 20,000 | 0.95 | 4.74 | 9.77 | 6.3e-05 | 4.86 |
| real outcomes, isotonic fit outside the draw | 100 | 20,000 | 1.40 | 5.88 | 11.20 | 1.4e-05 | 5.85 |
| real outcomes, isotonic fit outside the draw | 1000 | 20,000 | 2.25 | 8.52 | 14.74 | 6e-116 | 8.26 |

**Smallest effect detected with 80% power by the DeFacto test and by a reference test told the form of the problem, and sample-size efficiency, (reference / DeFacto) squared (%)**

| Test | n | DeFacto | reference | efficiency |
|---|---|---|---|---|
| KS drift, continuous | 30 | 0.898 | 0.727 | 65 |
| KS drift, continuous | 100 | 0.484 | 0.391 | 65 |
| KS drift, continuous | 300 | 0.266 | 0.242 | 83 |
| KS drift, continuous | 1000 | 0.156 | 0.133 | 72 |
| KS drift, 5-point | 30 | 0.953 | 0.750 | 62 |
| KS drift, 5-point | 100 | 0.500 | 0.422 | 71 |
| KS drift, 5-point | 300 | 0.281 | 0.234 | 69 |
| KS drift, 5-point | 1000 | 0.156 | 0.141 | 81 |
| Calibration test | 30 | 0.195 | 0.213 | 119 |
| Calibration test | 100 | 0.105 | 0.104 | 96 |
| Calibration test | 300 | 0.061 | 0.055 | 82 |
| Calibration test | 1000 | 0.033 | 0.029 | 78 |
| Calibration test, verbalized | 30 | 0.209 | 0.199 | 91 |
| Calibration test, verbalized | 100 | 0.109 | 0.102 | 86 |
| Calibration test, verbalized | 300 | 0.064 | 0.059 | 83 |
| Calibration test, verbalized | 1000 | 0.035 | 0.031 | 79 |
| Max-gap test, 4 groups | 30 | 0.663 | 0.603 | 83 |
| Max-gap test, 4 groups | 100 | 0.363 | 0.341 | 88 |
| Max-gap test, 4 groups | 300 | 0.200 | 0.188 | 88 |
| Max-gap test, 4 groups | 1000 | 0.106 | 0.094 | 78 |

**Standard tests from the literature against DeFacto's, rejection rate (%) at 0.05, 1,000 draws per cell. Where a column names two tests, calibration rows use the first and drift rows the second**

| Scenario | n | ECE test / KS | Spiegelhalter / MMD | Hosmer-Lemeshow / classifier | SKCE | smooth ECE |
|---|---|---|---|---|---|---|
| sim cal effect 0 | 30 | 4.2 | 4.1 | 10.0 | 4.5 | 4.8 |
| sim cal effect 0 | 100 | 5.2 | 5.3 | 5.4 | 6.0 | 5.4 |
| sim cal effect 0 | 300 | 5.4 | 5.0 | 6.6 | 4.2 | 4.3 |
| sim cal effect 0.05 | 30 | 15.8 | 17.9 | 26.3 | 12.0 | 15.3 |
| sim cal effect 0.05 | 100 | 22.0 | 34.8 | 35.9 | 25.6 | 31.6 |
| sim cal effect 0.05 | 300 | 47.3 | 70.0 | 59.0 | 57.8 | 61.5 |
| sim cal effect 0.10 | 30 | 28.0 | 38.7 | 45.2 | 26.2 | 34.0 |
| sim cal effect 0.10 | 100 | 59.2 | 79.4 | 72.1 | 68.3 | 75.0 |
| sim cal effect 0.10 | 300 | 95.3 | 99.7 | 97.8 | 98.3 | 98.7 |
| real cal null (fresh outcomes) | 30 | 6.0 | 4.9 | 13.4 | 6.0 | 4.7 |
| real cal null (fresh outcomes) | 100 | 4.2 | 3.9 | 11.4 | 4.7 | 5.0 |
| real cal null (fresh outcomes) | 300 | 5.0 | 4.3 | 9.1 | 3.7 | 3.8 |
| real cal mnli raw | 30 | 56.3 | 58.3 | 63.2 | 49.3 | 57.1 |
| real cal mnli raw | 100 | 76.6 | 83.0 | 85.3 | 74.3 | 79.0 |
| real cal mnli raw | 300 | 92.1 | 96.6 | 96.6 | 93.4 | 94.3 |
| real cal hans raw | 30 | 98.1 | 99.3 | 99.3 | 97.1 | 98.0 |
| real cal hans raw | 100 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 |
| real cal hans raw | 300 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| real cal anli raw | 30 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 |
| real cal anli raw | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| real cal anli raw | 300 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| sim drift cont 0 | 30 | 3.1 | 4.8 | 3.4 |  |  |
| sim drift cont 0 | 100 | 4.3 | 5.3 | 5.1 |  |  |
| sim drift cont 0 | 300 | 4.0 | 3.7 | 4.9 |  |  |
| sim drift cont 0.2 | 30 | 7.5 | 8.0 | 5.9 |  |  |
| sim drift cont 0.2 | 100 | 18.5 | 17.2 | 7.0 |  |  |
| sim drift cont 0.2 | 300 | 55.2 | 48.3 | 17.2 |  |  |
| sim drift cont 0.5 | 30 | 34.1 | 33.1 | 18.1 |  |  |
| sim drift cont 0.5 | 100 | 84.0 | 80.7 | 40.5 |  |  |
| sim drift cont 0.5 | 300 | 100.0 | 100.0 | 85.8 |  |  |
| sim drift likert 0 | 30 | 3.0 | 5.6 | 5.7 |  |  |
| sim drift likert 0 | 100 | 3.3 | 4.6 | 4.0 |  |  |
| sim drift likert 0 | 300 | 5.2 | 5.3 | 5.6 |  |  |
| sim drift likert 0.2 | 30 | 5.9 | 7.9 | 6.0 |  |  |
| sim drift likert 0.2 | 100 | 14.9 | 15.6 | 6.2 |  |  |
| sim drift likert 0.2 | 300 | 50.6 | 47.2 | 15.0 |  |  |
| real drift halves (null) | 30 | 3.6 | 5.8 | 3.5 |  |  |
| real drift halves (null) | 100 | 4.1 | 5.1 | 4.0 |  |  |
| real drift halves (null) | 300 | 4.4 | 5.1 | 4.5 |  |  |
| real drift mismatched | 30 | 3.5 | 5.3 | 3.7 |  |  |
| real drift mismatched | 100 | 5.2 | 6.7 | 5.4 |  |  |
| real drift mismatched | 300 | 5.5 | 7.6 | 6.3 |  |  |
| real drift anli | 30 | 72.2 | 71.9 | 59.5 |  |  |
| real drift anli | 100 | 84.4 | 86.2 | 81.1 |  |  |
| real drift anli | 300 | 93.3 | 92.1 | 88.1 |  |  |

**MT-Bench, GPT-4 against 3,355 human pairwise judgments on 80 questions (kappa 0.483). Kappa: coverage (%) of the 95% interval without and with clusters. Subgroup: rejection rate (%) of the gap test permuting items and permuting questions. 1,000 draws per cell**

| Quantity | sample | items (no clusters) | questions (clusters) |
|---|---|---|---|
| kappa, interval covers | 5 questions | 73.4 | 95.2 |
| kappa, interval covers | 10 questions | 74.3 | 96.3 |
| kappa, interval covers | 20 questions | 75.0 | 95.4 |
| kappa, interval covers | 40 questions | 75.7 | 94.3 |
| kappa, interval covers | 30 judgments | 93.4 |  |
| kappa, interval covers | 100 judgments | 93.7 |  |
| kappa, interval covers | 300 judgments | 95.6 |  |
| kappa, interval covers | 1000 judgments | 94.9 |  |
| subgroup, null (categories shuffled) | 8 questions | 48.2 | 1.7 |
| subgroup, null (categories shuffled) | 16 questions | 55.9 | 3.4 |
| subgroup, null (categories shuffled) | 40 questions | 60.3 | 6.9 |
| subgroup, null (categories shuffled) | 80 questions | 61.7 | 3.7 |
| subgroup, real categories | 8 questions | 54.5 | 2.9 |
| subgroup, real categories | 16 questions | 63.4 | 7.6 |
| subgroup, real categories | 40 questions | 72.9 | 10.9 |
| subgroup, real categories | 80 questions | 95.3 | 26.8 |

**Set level on GSM8K and MATH: share of 100-item test sets flagged (%), 500 draws per cell, clean or with 1% or 5% planted copies**

| Benchmark | Method | clean | 1%, 20% replaced | 1%, 30% replaced | 1%, numbers changed | 5%, 20% replaced | 5%, 30% replaced | 5%, numbers changed |
|---|---|---|---|---|---|---|---|---|
| GSM8K | DeFacto, level 0.6 | 20.8 | 98.0 | 30.2 | 100.0 | 100.0 | 63.8 | 100.0 |
| GSM8K | embedding, matched level | 21.0 | 79.4 | 49.4 | 98.8 | 100.0 | 90.6 | 100.0 |
| GSM8K | train-set level 0.01, n-gram | 0.0 | 0.0 | 0.0 | 0.0 | 99.4 | 1.2 | 100.0 |
| GSM8K | train-set level 0.01, embedding | 0.0 | 0.0 | 0.0 | 0.0 | 11.8 | 0.0 | 96.0 |
| GSM8K | train-set level 0.01, hybrid | 0.0 | 0.0 | 0.0 | 0.0 | 95.8 | 2.4 | 99.8 |
| MATH | DeFacto, level 0.6 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| MATH | embedding, matched level | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| MATH | train-set level 0.01, n-gram | 3.0 | 2.0 | 1.6 | 4.2 | 2.2 | 1.6 | 8.2 |
| MATH | train-set level 0.01, embedding | 3.4 | 2.8 | 3.6 | 1.8 | 3.8 | 2.2 | 7.2 |
| MATH | train-set level 0.01, hybrid | 6.2 | 5.0 | 6.4 | 6.2 | 6.0 | 5.6 | 15.8 |

**Item level on GSM8K and MATH: clean test items called copies (%) and planted copies found (%). The matched embedding level calls as many clean items copies as DeFacto. Train-set levels flag an item whose similarity to train exceeds that of all but the given share of 1,000 held-out train items**

| Benchmark | Method | clean | verbatim | 10% replaced | 20% replaced | 30% replaced | numbers changed | reordered |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 13-gram, any match | 0.2 | 100.0 | 81.3 | 32.2 | 5.5 | 77.3 | 91.0 |
| GSM8K | DeFacto, n-gram coverage | 0.1 | 100.0 | 24.7 | 0.8 | 0.0 | 40.5 | 69.5 |
| GSM8K | DeFacto, level 0.6 | 0.2 | 100.0 | 99.8 | 96.8 | 15.5 | 99.5 | 100.0 |
| GSM8K | embedding cosine 0.9 | 0.0 | 100.0 | 91.5 | 45.7 | 13.2 | 95.2 | 96.8 |
| GSM8K | embedding cosine 0.875 | 0.2 | 100.0 | 98.3 | 72.8 | 37.0 | 98.3 | 99.3 |
| GSM8K | train-set level 0.01, n-gram | 0.2 | 100.0 | 99.8 | 96.0 | 13.2 | 99.5 | 100.0 |
| GSM8K | train-set level 0.01, embedding | 0.0 | 100.0 | 91.3 | 44.7 | 12.8 | 94.8 | 96.7 |
| GSM8K | train-set level 0.01, hybrid | 0.1 | 100.0 | 99.8 | 92.8 | 26.0 | 99.7 | 100.0 |
| GSM8K | train-set level 0.05, n-gram | 4.3 | 100.0 | 99.8 | 99.7 | 95.2 | 99.8 | 100.0 |
| GSM8K | train-set level 0.05, embedding | 3.4 | 100.0 | 100.0 | 97.7 | 87.2 | 99.7 | 100.0 |
| GSM8K | train-set level 0.05, hybrid | 5.2 | 100.0 | 99.8 | 99.7 | 95.8 | 99.8 | 100.0 |
| MATH | 13-gram, any match | 8.5 | 100.0 | 54.2 | 18.3 | 3.2 | 52.3 | 94.0 |
| MATH | DeFacto, n-gram coverage | 4.5 | 100.0 | 16.5 | 0.5 | 0.0 | 31.7 | 85.0 |
| MATH | DeFacto, level 0.6 | 15.3 | 100.0 | 80.2 | 60.8 | 7.2 | 70.7 | 99.5 |
| MATH | embedding cosine 0.9 | 5.1 | 100.0 | 71.3 | 33.2 | 11.5 | 42.8 | 96.7 |
| MATH | embedding cosine 0.824 | 15.3 | 100.0 | 97.0 | 87.7 | 69.3 | 64.7 | 98.5 |
| MATH | train-set level 0.01, n-gram | 1.1 | 100.0 | 0.0 | 0.0 | 0.0 | 13.8 | 98.3 |
| MATH | train-set level 0.01, embedding | 1.1 | 100.0 | 3.0 | 0.8 | 0.0 | 12.3 | 75.5 |
| MATH | train-set level 0.01, hybrid | 1.5 | 100.0 | 1.2 | 0.0 | 0.0 | 16.3 | 98.2 |
| MATH | train-set level 0.05, n-gram | 6.4 | 100.0 | 56.5 | 0.5 | 0.0 | 44.7 | 99.5 |
| MATH | train-set level 0.05, embedding | 4.9 | 100.0 | 68.2 | 30.5 | 10.5 | 41.5 | 96.7 |
| MATH | train-set level 0.05, hybrid | 5.3 | 100.0 | 67.2 | 9.0 | 0.0 | 44.3 | 99.3 |
