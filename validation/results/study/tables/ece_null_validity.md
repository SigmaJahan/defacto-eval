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
