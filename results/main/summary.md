# Results summary

Accurate fact count is the expected number of facts answered exactly under stochastic decoding (paper, Definition 3.4). Cells show the mean ± standard deviation across seeds, with the share of the 2 bits/parameter limit in parentheses.

## Power-law exponent beta = 0.5

| Condition | 1x capacity | 2x capacity | 4x capacity |
| --- | --- | --- | --- |
| C1 standard | 3,764 ± 268 (15%) | 1,665 ± 240 (7%) | 705 ± 65 (3%) |
| C2 LossHF (paper) | 2,343 ± 364 (10%) | 184 ± 100 (1%) | 105 ± 16 (0%) |
| C3 focal | 2,312 ± 6 (10%) | 1,207 ± 478 (5%) | 486 ± 70 (2%) |
| C3 focal, token level | 780 ± 173 (3%) | 170 ± 27 (1%) | 80 ± 17 (0%) |
| C4 inverse frequency | 1,092 ± 456 (4%) | 2 ± 2 (0%) | 0 ± 0 (0%) |
| C4 inverse frequency, lam 0.5 | 2,108 ± 419 (9%) | 196 ± 48 (1%) | 3 ± 1 (0%) |
| C5 soft LossHF | 8,344 ± 6,777 (34%) | 528 ± 29 (2%) | 179 ± 40 (1%) |
| C5 soft LossHF, floor 0.1 | 3,839 ± 724 (16%) | 658 ± 53 (3%) | 298 ± 25 (1%) |
| C5 soft LossHF, floor 0.3 | 3,964 ± 938 (16%) | 946 ± 291 (4%) | 429 ± 133 (2%) |

## Power-law exponent beta = 1

| Condition | 1x capacity | 2x capacity | 4x capacity |
| --- | --- | --- | --- |
| C1 standard | 6,485 ± 323 (27%) | 5,665 ± 15 (23%) | 4,733 ± 41 (19%) |
| C2 LossHF (paper) | 12,684 ± 5 (52%) | 8,909 ± 10 (37%) | 3,273 ± 167 (13%) |
| C3 focal | 4,712 ± 134 (19%) | 3,710 ± 65 (15%) | 3,232 ± 246 (13%) |
| C3 focal, token level | 1,927 ± 100 (8%) | 1,394 ± 112 (6%) | 1,249 ± 118 (5%) |
| C4 inverse frequency | 0 ± 0 (0%) | 0 ± 0 (0%) | 0 ± 0 (0%) |
| C4 inverse frequency, lam 0.5 | 1,838 ± 981 (8%) | 418 ± 83 (2%) | 48 ± 17 (0%) |
| C5 soft LossHF | 3,654 ± 30 (15%) | 6,095 ± 22 (25%) | 8,984 ± 141 (37%) |
| C5 soft LossHF, floor 0.1 | 5,959 ± 516 (25%) | 6,240 ± 82 (26%) | 6,199 ± 392 (26%) |
| C5 soft LossHF, floor 0.3 | 6,609 ± 19 (27%) | 5,955 ± 59 (25%) | 5,489 ± 31 (23%) |

## Compute and effective batch

| Condition | beta | Ratio | Total FLOPs | Wall s | Effective batch share |
| --- | --- | --- | --- | --- | --- |
| C1 standard | 0.5 | 1 | 1.01e+15 | 82 | 1.00 |
| C2 LossHF (paper) | 0.5 | 1 | 2.54e+15 | 172 | 1.00 |
| C3 focal | 0.5 | 1 | 1.01e+15 | 81 | 0.79 |
| C3 focal, token level | 0.5 | 1 | 1.01e+15 | 81 | 0.58 |
| C4 inverse frequency | 0.5 | 1 | 1.01e+15 | 81 | 0.75 |
| C4 inverse frequency, lam 0.5 | 0.5 | 1 | 1.01e+15 | 81 | 0.89 |
| C5 soft LossHF | 0.5 | 1 | 1.01e+15 | 82 | 0.42 |
| C5 soft LossHF, floor 0.1 | 0.5 | 1 | 1.01e+15 | 82 | 0.73 |
| C5 soft LossHF, floor 0.3 | 0.5 | 1 | 1.01e+15 | 82 | 0.89 |
| C1 standard | 0.5 | 2 | 1.01e+15 | 82 | 1.00 |
| C2 LossHF (paper) | 0.5 | 2 | 1.89e+15 | 135 | 1.00 |
| C3 focal | 0.5 | 2 | 1.01e+15 | 82 | 0.89 |
| C3 focal, token level | 0.5 | 2 | 1.01e+15 | 81 | 0.77 |
| C4 inverse frequency | 0.5 | 2 | 1.01e+15 | 82 | 0.75 |
| C4 inverse frequency, lam 0.5 | 0.5 | 2 | 1.01e+15 | 82 | 0.89 |
| C5 soft LossHF | 0.5 | 2 | 1.01e+15 | 82 | 0.65 |
| C5 soft LossHF, floor 0.1 | 0.5 | 2 | 1.01e+15 | 82 | 0.79 |
| C5 soft LossHF, floor 0.3 | 0.5 | 2 | 1.01e+15 | 82 | 0.93 |
| C1 standard | 0.5 | 4 | 1.01e+15 | 82 | 1.00 |
| C2 LossHF (paper) | 0.5 | 4 | 1.69e+15 | 123 | 1.00 |
| C3 focal | 0.5 | 4 | 1.01e+15 | 82 | 0.95 |
| C3 focal, token level | 0.5 | 4 | 1.01e+15 | 82 | 0.90 |
| C4 inverse frequency | 0.5 | 4 | 1.01e+15 | 82 | 0.75 |
| C4 inverse frequency, lam 0.5 | 0.5 | 4 | 1.01e+15 | 82 | 0.89 |
| C5 soft LossHF | 0.5 | 4 | 1.01e+15 | 82 | 0.82 |
| C5 soft LossHF, floor 0.1 | 0.5 | 4 | 1.01e+15 | 83 | 0.90 |
| C5 soft LossHF, floor 0.3 | 0.5 | 4 | 1.01e+15 | 82 | 0.96 |
| C1 standard | 1 | 1 | 1.01e+15 | 81 | 1.00 |
| C2 LossHF (paper) | 1 | 1 | 1.51e+16 | 890 | 1.00 |
| C3 focal | 1 | 1 | 1.01e+15 | 81 | 0.20 |
| C3 focal, token level | 1 | 1 | 1.01e+15 | 81 | 0.14 |
| C4 inverse frequency | 1 | 1 | 1.01e+15 | 81 | 0.19 |
| C4 inverse frequency, lam 0.5 | 1 | 1 | 1.01e+15 | 81 | 0.37 |
| C5 soft LossHF | 1 | 1 | 1.01e+15 | 82 | 0.08 |
| C5 soft LossHF, floor 0.1 | 1 | 1 | 1.01e+15 | 82 | 0.64 |
| C5 soft LossHF, floor 0.3 | 1 | 1 | 1.01e+15 | 82 | 0.93 |
| C1 standard | 1 | 2 | 1.01e+15 | 82 | 1.00 |
| C2 LossHF (paper) | 1 | 2 | 1.03e+16 | 619 | 1.00 |
| C3 focal | 1 | 2 | 1.01e+15 | 82 | 0.27 |
| C3 focal, token level | 1 | 2 | 1.01e+15 | 81 | 0.19 |
| C4 inverse frequency | 1 | 2 | 1.01e+15 | 82 | 0.18 |
| C4 inverse frequency, lam 0.5 | 1 | 2 | 1.01e+15 | 82 | 0.35 |
| C5 soft LossHF | 1 | 2 | 1.01e+15 | 82 | 0.09 |
| C5 soft LossHF, floor 0.1 | 1 | 2 | 1.01e+15 | 82 | 0.74 |
| C5 soft LossHF, floor 0.3 | 1 | 2 | 1.01e+15 | 82 | 0.96 |
| C1 standard | 1 | 4 | 1.01e+15 | 82 | 1.00 |
| C2 LossHF (paper) | 1 | 4 | 5.35e+15 | 334 | 1.00 |
| C3 focal | 1 | 4 | 1.01e+15 | 82 | 0.32 |
| C3 focal, token level | 1 | 4 | 1.01e+15 | 82 | 0.24 |
| C4 inverse frequency | 1 | 4 | 1.01e+15 | 82 | 0.17 |
| C4 inverse frequency, lam 0.5 | 1 | 4 | 1.01e+15 | 82 | 0.33 |
| C5 soft LossHF | 1 | 4 | 1.01e+15 | 82 | 0.08 |
| C5 soft LossHF, floor 0.1 | 1 | 4 | 1.01e+15 | 82 | 0.78 |
| C5 soft LossHF, floor 0.3 | 1 | 4 | 1.01e+15 | 82 | 0.97 |
