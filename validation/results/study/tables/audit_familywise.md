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
