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
