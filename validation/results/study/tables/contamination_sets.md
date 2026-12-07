**GSM8K test sets of 100 items flagged as contaminated (%), clean and with 1% planted copies of train items, 500 draws per cell**

| Format: method | clean | clean, item 632 removed | verbatim | 10% words replaced | 20% words replaced | numbers changed | sentences reordered |
|---|---|---|---|---|---|---|---|
| raw: 13-gram, any match | 20.8 | 14.2 | 100.0 | 85.0 | 39.2 | 80.8 | 94.6 |
| raw: n-gram coverage, filtered | 0.0 | 0.0 | 100.0 | 3.6 | 0.0 | 18.2 | 39.0 |
| raw: + aligned coverage | 8.8 | 0.0 | 100.0 | 96.4 | 7.0 | 92.4 | 100.0 |
| template: 13-gram, any match | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| template: n-gram coverage, filtered | 0.0 | 0.0 | 100.0 | 13.6 | 0.0 | 41.6 | 12.4 |
| template: + aligned coverage | 0.0 | 0.0 | 100.0 | 96.4 | 1.2 | 92.0 | 100.0 |
