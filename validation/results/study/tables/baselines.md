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
