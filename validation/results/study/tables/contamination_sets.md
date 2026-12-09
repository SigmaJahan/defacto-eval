**GSM8K test sets of 100 items flagged as contaminated (%), clean and with 1% planted copies of train items, 500 draws per cell**

| Format: method | clean | clean, 5 reused items removed | verbatim | 10% words replaced | 20% words replaced | numbers changed | sentences reordered |
|---|---|---|---|---|---|---|---|
| raw: 13-gram, any match | 20.8 | 8.8 | 100.0 | 85.0 | 39.2 | 80.8 | 94.6 |
| raw: n-gram coverage, filtered | 6.4 | 0.0 | 100.0 | 31.0 | 6.4 | 44.4 | 77.6 |
| raw: + aligned coverage, level 0.8 | 8.8 | 0.0 | 100.0 | 96.4 | 7.0 | 92.4 | 100.0 |
| raw: + aligned coverage, level 0.6 | 19.8 | 0.0 | 100.0 | 100.0 | 96.0 | 100.0 | 100.0 |
| template: 13-gram, any match | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| template: n-gram coverage, filtered | 0.0 | 0.0 | 100.0 | 61.4 | 5.0 | 81.0 | 51.0 |
| template: + aligned coverage, level 0.8 | 0.0 | 0.0 | 100.0 | 96.4 | 1.2 | 92.0 | 100.0 |
| template: + aligned coverage, level 0.6 | 25.2 | 0.0 | 100.0 | 100.0 | 96.6 | 100.0 | 100.0 |
