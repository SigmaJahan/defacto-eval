**Item level on GSM8K and MATH: clean test items called copies (%) and planted copies found (%). The matched embedding level calls as many clean items copies as DeFacto. Train-set levels flag an item whose similarity to train exceeds that of all but the given share of 1,000 held-out train items**

| Benchmark | Method | clean | verbatim | 10% replaced | 20% replaced | 30% replaced | numbers changed | reordered |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 13-gram, any match | 0.2 | 100.0 | 81.3 | 32.2 | 5.5 | 77.3 | 91.0 |
| GSM8K | DeFacto, n-gram coverage | 0.1 | 100.0 | 24.7 | 0.8 | 0.0 | 40.5 | 69.5 |
| GSM8K | DeFacto, level 0.6 | 0.2 | 100.0 | 99.8 | 96.8 | 15.5 | 99.5 | 100.0 |
| GSM8K | embedding cosine 0.9 | 0.0 | 100.0 | 91.5 | 45.7 | 13.2 | 95.2 | 96.8 |
| GSM8K | embedding cosine 0.875 | 0.2 | 100.0 | 98.3 | 72.8 | 37.0 | 98.3 | 99.3 |
| GSM8K | train-set level 0.01, n-gram | 0.2 | 100.0 | 99.8 | 96.0 | 13.2 | 99.5 | 100.0 |
| GSM8K | train-set level 0.01, embedding | 0.0 | 100.0 | 91.3 | 44.7 | 12.8 | 94.8 | 96.7 |
| GSM8K | train-set level 0.01, hybrid | 0.1 | 100.0 | 99.8 | 92.8 | 26.0 | 99.7 | 100.0 |
| GSM8K | train-set level 0.05, n-gram | 4.2 | 100.0 | 99.8 | 99.7 | 95.0 | 99.8 | 100.0 |
| GSM8K | train-set level 0.05, embedding | 3.4 | 100.0 | 100.0 | 97.7 | 87.2 | 99.7 | 100.0 |
| GSM8K | train-set level 0.05, hybrid | 5.2 | 100.0 | 99.8 | 99.7 | 95.8 | 99.8 | 100.0 |
| MATH | 13-gram, any match | 8.5 | 100.0 | 54.2 | 18.3 | 3.2 | 52.3 | 94.0 |
| MATH | DeFacto, n-gram coverage | 4.5 | 100.0 | 16.5 | 0.5 | 0.0 | 31.7 | 85.0 |
| MATH | DeFacto, level 0.6 | 15.3 | 100.0 | 80.2 | 60.8 | 7.2 | 70.7 | 99.5 |
| MATH | embedding cosine 0.9 | 5.1 | 100.0 | 71.3 | 33.2 | 11.5 | 42.8 | 96.7 |
| MATH | embedding cosine 0.824 | 15.3 | 100.0 | 97.0 | 87.5 | 69.3 | 64.7 | 98.5 |
| MATH | train-set level 0.01, n-gram | 1.1 | 100.0 | 0.0 | 0.0 | 0.0 | 13.8 | 98.3 |
| MATH | train-set level 0.01, embedding | 1.1 | 100.0 | 3.0 | 0.8 | 0.0 | 12.3 | 75.5 |
| MATH | train-set level 0.01, hybrid | 1.5 | 100.0 | 1.2 | 0.0 | 0.0 | 16.3 | 98.2 |
| MATH | train-set level 0.05, n-gram | 6.4 | 100.0 | 56.5 | 0.5 | 0.0 | 44.7 | 99.5 |
| MATH | train-set level 0.05, embedding | 4.9 | 100.0 | 68.2 | 30.5 | 10.5 | 41.5 | 96.7 |
| MATH | train-set level 0.05, hybrid | 5.3 | 100.0 | 67.2 | 9.0 | 0.0 | 44.3 | 99.3 |
