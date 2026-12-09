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
