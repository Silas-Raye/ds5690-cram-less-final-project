# Results summary

Accurate fact count is the expected number of facts answered exactly under stochastic decoding (paper, Definition 3.4). Cells show the mean ± standard deviation across seeds, with the share of the 2 bits/parameter limit in parentheses.

## Power-law exponent beta = 1

| Condition | 2x capacity |
| --- | --- |
| C1 standard | 7,389 (30%) |
| C2 LossHF (paper) | 15,603 (64%) |
| C5 soft LossHF | 6,288 (26%) |

## Compute and effective batch

| Condition | beta | Ratio | Total FLOPs | Wall s | Effective batch share |
| --- | --- | --- | --- | --- | --- |
| C1 standard | 1 | 2 | 2.02e+15 | 164 | 1.00 |
| C2 LossHF (paper) | 1 | 2 | 2.59e+16 | 1,537 | 1.00 |
| C5 soft LossHF | 1 | 2 | 2.02e+15 | 164 | 0.09 |
