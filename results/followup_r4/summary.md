# Results summary

Accurate fact count is the expected number of facts answered exactly under stochastic decoding (paper, Definition 3.4). Cells show the mean ± standard deviation across seeds, with the share of the 2 bits/parameter limit in parentheses.

## Power-law exponent beta = 1

| Condition | 4x capacity |
| --- | --- |
| C1 standard | 7,850 ± 161 (32%) |
| C2 LossHF (paper) | 4,678 ± 53 (19%) |
| C5 soft LossHF | 9,878 ± 3 (41%) |

## Compute and effective batch

| Condition | beta | Ratio | Total FLOPs | Wall s | Effective batch share |
| --- | --- | --- | --- | --- | --- |
| C1 standard | 1 | 4 | 4.05e+15 | 326 | 1.00 |
| C2 LossHF (paper) | 1 | 4 | 2.63e+16 | 1,604 | 1.00 |
| C5 soft LossHF | 1 | 4 | 4.05e+15 | 326 | 0.06 |
