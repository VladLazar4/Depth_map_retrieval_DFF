# Part 4 - key numbers for the report

All errors in planes (1 plane = (z_max - z_min) / 250).

## 1. Agreement with the paper (b<>com, Eq. 7 as printed: divided by all pixels)

- Table 2: log-correlation with the paper r = 0.57, median |ours - paper| = 2.23 planes over 60 cells
- Table 3: log-correlation with the paper r = 0.53, median |ours - paper| = 1.82 planes over 60 cells

| Operator, 13x13, voting | Paper argmax/auto | Ours argmax/auto (Eq. 7) |
|---|---|---|
| GLVA | 8.78 / 1.91 | 8.52 / 1.92 |
| GLVN | 7.51 / 2.99 | 7.30 / 1.22 |
| CONT | 9.39 / 1.54 | 9.71 / 1.60 |
| GRAT | 9.35 / 3.13 | 9.56 / 1.71 |
| LAPD | 9.11 / 3.00 | 9.53 / 1.28 |
| DCTE | 8.95 / 8.84 | 6.54 / 0.34 |

## 2. Same results per object pixel

- Best on b<>com: DCTE 13x13 auto_switch voting=yes: 3.34 planes (0.164 mm), Eq. 7 value 0.34
  - per-object-pixel error / Eq. 7 error = 7.1 (so the counted object pixels are about 14% of the image)
- Best on rook: GLVN 21x21 argmax voting=no: 1.93 planes (0.070 mm), Eq. 7 value 0.28
  - per-object-pixel error / Eq. 7 error = 6.8 (so the counted object pixels are about 15% of the image)

## 3. Gains at 13x13 (object pixels)

| Operator | b<>com: Auto-Switch | b<>com: Voting | Rook: Auto-Switch | Rook: Voting |
|---|---|---|---|---|
| GLVA | 59% | 29% | -21% | 63% |
| GLVN | 72% | 27% | 10% | 53% |
| CONT | 70% | 20% | 5% | -7% |
| GRAT | 68% | 20% | 12% | -2% |
| LAPD | 74% | 20% | 22% | 2% |
| DCTE | 88% | 40% | 20% | 51% |

## 4. Per scene, 13x13, Auto-Switch + voting (object pixels)

| Scene | GLVA | GLVN | CONT | GRAT | LAPD | DCTE |
|---|---|---|---|---|---|---|
| cars | 24.1 | 14.6 | 16.0 | 16.5 | 11.6 | 3.9 |
| dices | 6.0 | 3.5 | 8.2 | 9.0 | 7.7 | 2.2 |
| piano | 14.3 | 10.9 | 10.8 | 11.6 | 7.4 | 1.1 |
| table | 34.7 | 18.9 | 41.4 | 45.4 | 39.4 | 7.6 |
| woods | 6.5 | 3.7 | 3.9 | 4.0 | 3.1 | 1.9 |
| rook | 3.4 | 2.4 | 70.9 | 64.9 | 55.9 | 3.3 |

## 5. Best patch size per operator (Auto-Switch + voting, object pixels)

| Operator | b<>com | Rook |
|---|---|---|
| GLVA | 9x9 (16.92) | 13x13 (3.39) |
| GLVN | 21x21 (8.00) | 17x17 (2.32) |
| CONT | 13x13 (16.06) | 5x5 (39.80) |
| GRAT | 13x13 (17.33) | 5x5 (36.75) |
| LAPD | 13x13 (13.84) | 21x21 (48.45) |
| DCTE | 13x13 (3.34) | 17x17 (2.57) |
