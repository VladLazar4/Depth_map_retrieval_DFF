# Extensions - mean over the b<>com scenes

Scenes: cars, dices, piano, table, woods. Error of an object pixel in planes, 13 x 13 patch; 'paper' = Auto-Switch + voting.

## E1 confidence-weighted voting and E3 sub-plane depth

| Operator | Paper method | E1 z-score | E1 z-score^2 | E1 relative peak | E3 sub-plane |
|---|---|---|---|---|---|
| GLVN | 10.31 | 9.94 (-4%) | 9.71 (-6%) | 9.80 (-5%) | 10.20 (-1%) |
| DCTE | 3.33 | 3.16 (-5%) | 3.07 (-8%) | 3.14 (-6%) | 3.20 (-4%) |
| LAPD | 13.84 | 13.48 (-3%) | 13.24 (-4%) | 13.46 (-3%) | 13.71 (-1%) |
| CONT | 16.08 | 15.59 (-3%) | 15.29 (-5%) | 15.57 (-3%) | 15.94 (-1%) |

## E2 confidence map: error of the most confident pixels

| Operator | 10% | 25% | 50% | 75% | 90% | 100% | corr(confidence, error) |
|---|---|---|---|---|---|---|---|
| GLVN | 0.83 | 1.58 | 3.03 | 4.85 | 7.21 | 10.31 | -0.28 |
| DCTE | 0.62 | 0.93 | 1.27 | 1.76 | 2.32 | 3.33 | -0.24 |
| LAPD | 0.45 | 1.49 | 4.91 | 8.26 | 10.44 | 13.84 | -0.32 |
| CONT | 0.72 | 2.61 | 5.83 | 9.58 | 12.35 | 16.08 | -0.32 |

## E6 fewer planes and coarse-to-fine

| Operator | N = 250 (paper) | N = 125 | N = 50 | N = 25 | coarse-to-fine (25 + 21) | FM time, 250 planes [s] |
|---|---|---|---|---|---|---|
| GLVN | 10.31 | 10.36 | 11.80 | 22.35 | 17.72 | 25 |
| DCTE | 3.33 | 3.39 | 4.28 | 12.15 | 7.60 | 144 |
| LAPD | 13.84 | 14.41 | 19.84 | 40.42 | 32.28 | 73 |
| CONT | 16.08 | 16.87 | 23.65 | 43.86 | 36.03 | 32 |

## E5 operator fusion

| Operators | Error |
|---|---|
| GLVN + DCTE | 3.96 |
| GLVN + LAPD | 9.98 |
| DCTE + LAPD | 3.25 |
| GLVN + DCTE + LAPD | 4.12 |

## E4 denoising before the focus measure

Scenes: cars, dices, piano, table, woods

| Operator | Filter | Error | Paper method on the same scenes |
|---|---|---|---|
| GLVN | gauss 1.0 | 22.87 (+122%) | 10.31 |
| GLVN | gauss 2.0 | 33.25 (+223%) | 10.31 |
| GLVN | median 3 | 22.37 (+117%) | 10.31 |
| DCTE | gauss 1.0 | 21.71 (+552%) | 3.33 |
| DCTE | median 3 | 18.81 (+465%) | 3.33 |
