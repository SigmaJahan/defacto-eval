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
