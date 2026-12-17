# Results summary

Accurate fact count is the expected number of facts answered exactly under stochastic decoding (paper, Definition 3.4). Cells show the mean ± standard deviation across seeds, with the share of the 2 bits/parameter limit in parentheses.

## Power-law exponent beta = 1

| Condition | 4x capacity |
| --- | --- |
| C1 standard | 7,964 (33%) |
| C2 LossHF (paper) | 4,716 (19%) |
| C5 soft LossHF | 9,880 (41%) |

## Compute and effective batch

| Condition | beta | Ratio | Total FLOPs | Wall s | Effective batch share |
| --- | --- | --- | --- | --- | --- |
| C1 standard | 1 | 4 | 4.05e+15 | 329 | 1.00 |
| C2 LossHF (paper) | 1 | 4 | 2.66e+16 | 1,630 | 1.00 |
| C5 soft LossHF | 1 | 4 | 4.05e+15 | 330 | 0.06 |
