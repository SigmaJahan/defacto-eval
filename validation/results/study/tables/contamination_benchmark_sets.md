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
