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
