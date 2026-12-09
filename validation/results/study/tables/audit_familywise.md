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
