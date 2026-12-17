# Results summary

Accurate fact count is the expected number of facts answered exactly under stochastic decoding (paper, Definition 3.4). Cells show the mean ± standard deviation across seeds, with the share of the 2 bits/parameter limit in parentheses.

## Power-law exponent beta = 1

| Condition | 2x capacity |
| --- | --- |
| C1 standard | 5,326 (22%) |
| C2 LossHF a=0.8 | 10,187 (42%) |
| C2 LossHF a=0.9 | 10,832 (45%) |
| C2 LossHF a=0.95 | 3,474 (14%) |
| C5 soft LossHF a=0.8 | 6,105 (25%) |
| C5 soft LossHF a=0.9 | 5,368 (22%) |
| C5 soft LossHF a=0.95 | 2,182 (9%) |

## Compute and effective batch

| Condition | beta | Ratio | Total FLOPs | Wall s | Effective batch share |
| --- | --- | --- | --- | --- | --- |
| C1 standard | 1 | 2 | 1.01e+15 | 81 | 1.00 |
| C2 LossHF a=0.8 | 1 | 2 | 1.87e+16 | 1,074 | 1.00 |
| C2 LossHF a=0.9 | 1 | 2 | 1.08e+16 | 629 | 1.00 |
| C2 LossHF a=0.95 | 1 | 2 | 5.95e+15 | 359 | 1.00 |
| C5 soft LossHF a=0.8 | 1 | 2 | 1.01e+15 | 80 | 0.09 |
| C5 soft LossHF a=0.9 | 1 | 2 | 1.01e+15 | 80 | 0.13 |
| C5 soft LossHF a=0.95 | 1 | 2 | 1.01e+15 | 80 | 0.17 |
