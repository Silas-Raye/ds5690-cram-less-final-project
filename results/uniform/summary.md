# Results summary

Accurate fact count is the expected number of facts answered exactly under stochastic decoding (paper, Definition 3.4). Cells show the mean ± standard deviation across seeds, with the share of the 2 bits/parameter limit in parentheses.

## Power-law exponent beta = 0

| Condition | 0.5x capacity | 1x capacity | 2x capacity | 4x capacity |
| --- | --- | --- | --- | --- |
| C1 standard | 11,652 (48%) | 2,977 (12%) | 79 (0%) | 0 (0%) |
| C2 LossHF (paper) | 10,896 (45%) | 180 (1%) | 12 (0%) | 0 (0%) |

## Compute and effective batch

| Condition | beta | Ratio | Total FLOPs | Wall s | Effective batch share |
| --- | --- | --- | --- | --- | --- |
| C1 standard | 0 | 0.5 | 1.01e+15 | 80 | 1.00 |
| C2 LossHF (paper) | 0 | 0.5 | 3.47e+15 | 224 | 1.00 |
| C1 standard | 0 | 1 | 1.01e+15 | 82 | 1.00 |
| C2 LossHF (paper) | 0 | 1 | 2.01e+15 | 142 | 1.00 |
| C1 standard | 0 | 2 | 1.01e+15 | 82 | 1.00 |
| C2 LossHF (paper) | 0 | 2 | 1.69e+15 | 123 | 1.00 |
| C1 standard | 0 | 4 | 1.01e+15 | 82 | 1.00 |
| C2 LossHF (paper) | 0 | 4 | 1.69e+15 | 123 | 1.00 |
