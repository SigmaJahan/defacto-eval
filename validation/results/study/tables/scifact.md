**Claim verifier on SciFact (339 pairs), 3 seeds: mean accuracy and kappa, ECE range, largest ECE p-value, severities, and KS D of confidence from MNLI matched**

| Model | accuracy | kappa | ECE | max p | calibration | confident errors | KS D |
|---|---|---|---|---|---|---|---|
| roberta | 0.602 | 0.40 | 0.19-0.19 | 0.001 | medium | high | 0.59-0.59 |
| sft | 0.642 | 0.45 | 0.19-0.21 | 0.001 | medium | high | 0.36-0.40 |
| sft_dpo | 0.629 | 0.44 | 0.24-0.28 | 0.001 | high/medium | high | 0.13-0.17 |
| sft_dpo_lr5e-6 | 0.658 | 0.48 | 0.17-0.19 | 0.001 | medium | high | 0.39-0.42 |
