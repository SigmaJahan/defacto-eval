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
