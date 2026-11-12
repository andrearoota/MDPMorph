# RQ2 effectiveness

9 baselines and 82 valid LLM candidates (82 distinct code), on the held-out suites x (original + 80 held-out mutants).

## Per MR

Baselines (`train_mutants_detected`: of 80 training mutants, used to pick the strongest)

| mr    |   mdr_mean |   mdr_min |   mdr_max |   fp_rate |   fp_suites |   mutants_detected |   seconds |   train_mutants_detected |
|:------|-----------:|----------:|----------:|----------:|------------:|-------------------:|----------:|-------------------------:|
| MR1.1 |     0.8575 |    0.85   |    0.875  |     0.095 |          10 |                 70 |     13.29 |                       70 |
| MR1.2 |     0.8475 |    0.8375 |    0.85   |     0.094 |          10 |                 68 |     13.66 |                       69 |
| MR1.3 |     0.4625 |    0.35   |    0.525  |     0     |           0 |                 56 |     13.13 |                       71 |
| MR2   |     0.1375 |    0.1375 |    0.1375 |     0     |           0 |                 11 |     14.85 |                       10 |
| MR3.1 |     0.1612 |    0.125  |    0.2125 |     0     |           0 |                 20 |     14.15 |                       31 |
| MR3.2 |     0.1825 |    0.1375 |    0.225  |     0     |           0 |                 22 |     13.74 |                       38 |
| MR3.3 |     0.1588 |    0.125  |    0.1875 |     0     |           0 |                 16 |     14.12 |                       31 |
| MR4   |     0.1138 |    0.0875 |    0.15   |     0     |           0 |                 16 |     15.67 |                       26 |
| MR5   |     0.235  |    0.1875 |    0.3    |     0     |           0 |                 33 |     14.92 |                       39 |

LLM MRs

| mr             | model   | prompt   |   mdr_mean |   mdr_min |   mdr_max |   fp_rate |   fp_suites |   mutants_detected |   seconds | evaluated_as   |
|:---------------|:--------|:---------|-----------:|----------:|----------:|----------:|------------:|-------------------:|----------:|:---------------|
| 9B_P3_run2_c7  | 9B      | P3       |     0.4475 |    0.425  |    0.4625 |     0     |           0 |                 53 |     18.21 | 9B_P3_run2_c7  |
| 9B_P1_run4_c6  | 9B      | P1       |     0.4475 |    0.425  |    0.4625 |     0     |           0 |                 53 |     82.41 | 9B_P1_run4_c6  |
| 2B_P1_run4_c7  | 2B      | P1       |     0.4037 |    0.3625 |    0.4375 |     0     |           0 |                 44 |     24.69 | 2B_P1_run4_c7  |
| 9B_P3_run3_c7  | 9B      | P3       |     0.4025 |    0.375  |    0.4375 |     0     |           0 |                 41 |     11.95 | 9B_P3_run3_c7  |
| 9B_P2_run5_c4  | 9B      | P2       |     0.395  |    0.2625 |    0.8125 |     0.001 |           1 |                 70 |     14.79 | 9B_P2_run5_c4  |
| 9B_P1_run4_c8  | 9B      | P1       |     0.3688 |    0.2625 |    0.775  |     0.001 |           1 |                 68 |     14.18 | 9B_P1_run4_c8  |
| 9B_P1_run1_c8  | 9B      | P1       |     0.3562 |    0.325  |    0.3875 |     0     |           0 |                 53 |     14.75 | 9B_P1_run1_c8  |
| 9B_P1_run1_c2  | 9B      | P1       |     0.3462 |    0.275  |    0.75   |     0.001 |           1 |                 63 |     14.33 | 9B_P1_run1_c2  |
| 9B_P2_run4_c5  | 9B      | P2       |     0.3462 |    0.275  |    0.75   |     0.001 |           1 |                 63 |     13.81 | 9B_P2_run4_c5  |
| 9B_P2_run5_c5  | 9B      | P2       |     0.3462 |    0.275  |    0.75   |     0.001 |           1 |                 63 |     13.79 | 9B_P2_run5_c5  |
| 9B_P2_run5_c10 | 9B      | P2       |     0.3462 |    0.275  |    0.75   |     0.001 |           1 |                 63 |     13.75 | 9B_P2_run5_c10 |
| 9B_P2_run4_c7  | 9B      | P2       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     12.94 | 9B_P2_run4_c7  |
| 4B_P2_run5_c6  | 4B      | P2       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     14.05 | 4B_P2_run5_c6  |
| 9B_P2_run4_c4  | 9B      | P2       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     14.44 | 9B_P2_run4_c4  |
| 9B_P2_run1_c1  | 9B      | P2       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     15.21 | 9B_P2_run1_c1  |
| 9B_P2_run5_c9  | 9B      | P2       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     13.55 | 9B_P2_run5_c9  |
| 9B_P1_run3_c7  | 9B      | P1       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     13.44 | 9B_P1_run3_c7  |
| 9B_P1_run3_c6  | 9B      | P1       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     13.42 | 9B_P1_run3_c6  |
| 9B_P3_run2_c2  | 9B      | P3       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     13.45 | 9B_P3_run2_c2  |
| 4B_P3_run1_c2  | 4B      | P3       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     14.69 | 4B_P3_run1_c2  |
| 9B_P1_run4_c9  | 9B      | P1       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     14.31 | 9B_P1_run4_c9  |
| 9B_P3_run5_c10 | 9B      | P3       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |      7.22 | 9B_P3_run5_c10 |
| 4B_P2_run5_c2  | 4B      | P2       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     14.55 | 4B_P2_run5_c2  |
| 4B_P1_run2_c4  | 4B      | P1       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     13.7  | 4B_P1_run2_c4  |
| 4B_P1_run2_c3  | 4B      | P1       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     13.49 | 4B_P1_run2_c3  |
| 4B_P1_run5_c2  | 4B      | P1       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     14.11 | 4B_P1_run5_c2  |
| 4B_P1_run5_c6  | 4B      | P1       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     14.66 | 4B_P1_run5_c6  |
| 4B_P1_run1_c5  | 4B      | P1       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |    147.58 | 4B_P1_run1_c5  |
| 4B_P1_run5_c10 | 4B      | P1       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     14.62 | 4B_P1_run5_c10 |
| 4B_P2_run2_c9  | 4B      | P2       |     0.3275 |    0.25   |    0.7    |     0.001 |           1 |                 59 |     13.95 | 4B_P2_run2_c9  |
| 9B_P3_run2_c10 | 9B      | P3       |     0.32   |    0.2    |    0.7    |     0.001 |           1 |                 63 |     14.31 | 9B_P3_run2_c10 |
| 9B_P3_run4_c1  | 9B      | P3       |     0.32   |    0.2    |    0.7    |     0.001 |           1 |                 63 |     10.1  | 9B_P3_run4_c1  |
| 9B_P2_run5_c3  | 9B      | P2       |     0.32   |    0.2    |    0.7    |     0.001 |           1 |                 63 |     13.01 | 9B_P2_run5_c3  |
| 9B_P1_run1_c9  | 9B      | P1       |     0.295  |    0.2375 |    0.4125 |     0     |           0 |                 39 |     13.67 | 9B_P1_run1_c9  |
| 9B_P1_run2_c9  | 9B      | P1       |     0.2663 |    0.2375 |    0.2875 |     0     |           0 |                 28 |     14.14 | 9B_P1_run2_c9  |
| 9B_P1_run5_c9  | 9B      | P1       |     0.2638 |    0.2    |    0.4    |     0     |           0 |                 37 |     15.13 | 9B_P1_run5_c9  |
| 9B_P2_run5_c8  | 9B      | P2       |     0.245  |    0.175  |    0.3125 |     0     |           0 |                 32 |     14.6  | 9B_P2_run5_c8  |
| 9B_P1_run2_c4  | 9B      | P1       |     0.2425 |    0.2125 |    0.275  |     0     |           0 |                 27 |     13.6  | 9B_P1_run2_c4  |
| 9B_P1_run2_c10 | 9B      | P1       |     0.2425 |    0.2    |    0.2625 |     0     |           0 |                 25 |     14.18 | 9B_P1_run2_c10 |
| 9B_P3_run3_c6  | 9B      | P3       |     0.2425 |    0.2    |    0.2625 |     0     |           0 |                 25 |     12.43 | 9B_P3_run3_c6  |
| 9B_P1_run3_c10 | 9B      | P1       |     0.2425 |    0.2    |    0.2625 |     0     |           0 |                 25 |     14.83 | 9B_P1_run3_c10 |
| 9B_P3_run5_c2  | 9B      | P3       |     0.2425 |    0.2    |    0.2625 |     0     |           0 |                 25 |      7.52 | 9B_P3_run5_c2  |
| 9B_P2_run5_c1  | 9B      | P2       |     0.2375 |    0.1875 |    0.3125 |     0     |           0 |                 33 |     13.22 | 9B_P2_run5_c1  |
| 9B_P1_run3_c1  | 9B      | P1       |     0.2362 |    0.1875 |    0.35   |     0     |           0 |                 36 |     14.1  | 9B_P1_run3_c1  |
| 9B_P1_run5_c8  | 9B      | P1       |     0.2362 |    0.1875 |    0.3    |     0     |           0 |                 32 |     15.34 | 9B_P1_run5_c8  |
| 9B_P2_run3_c4  | 9B      | P2       |     0.2325 |    0.1875 |    0.2875 |     0     |           0 |                 28 |     15.11 | 9B_P2_run3_c4  |
| 2B_P3_run2_c3  | 2B      | P3       |     0.2225 |    0.1875 |    0.25   |     0     |           0 |                 28 |     17.42 | 2B_P3_run2_c3  |
| 2B_P2_run5_c5  | 2B      | P2       |     0.2175 |    0.1625 |    0.3125 |     0     |           0 |                 29 |     13.57 | 2B_P2_run5_c5  |
| 9B_P3_run4_c4  | 9B      | P3       |     0.21   |    0.175  |    0.25   |     0     |           0 |                 25 |      7.53 | 9B_P3_run4_c4  |
| 4B_P2_run5_c8  | 4B      | P2       |     0.21   |    0.175  |    0.25   |     0     |           0 |                 24 |     17.23 | 4B_P2_run5_c8  |
| 9B_P2_run2_c7  | 9B      | P2       |     0.21   |    0.175  |    0.275  |     0     |           0 |                 27 |     56.66 | 9B_P2_run2_c7  |
| 2B_P3_run2_c1  | 2B      | P3       |     0.2075 |    0.1375 |    0.3125 |     0     |           0 |                 31 |     13.13 | 2B_P3_run2_c1  |
| 9B_P2_run4_c10 | 9B      | P2       |     0.2013 |    0.175  |    0.2375 |     0     |           0 |                 23 |     13.15 | 9B_P2_run4_c10 |
| 9B_P3_run3_c2  | 9B      | P3       |     0.1962 |    0.15   |    0.225  |     0     |           0 |                 24 |     16.7  | 9B_P3_run3_c2  |
| 9B_P2_run1_c8  | 9B      | P2       |     0.1912 |    0.1625 |    0.2125 |     0     |           0 |                 19 |     21.69 | 9B_P2_run1_c8  |
| 9B_P2_run1_c9  | 9B      | P2       |     0.1825 |    0.15   |    0.2125 |     0     |           0 |                 20 |     15.65 | 9B_P2_run1_c9  |
| 4B_P1_run2_c2  | 4B      | P1       |     0.1738 |    0.05   |    0.5    |     0.002 |           2 |                 47 |    192.5  | 4B_P1_run2_c2  |
| 9B_P3_run3_c1  | 9B      | P3       |     0.1738 |    0.15   |    0.2    |     0     |           0 |                 17 |     17.9  | 9B_P3_run3_c1  |
| 9B_P2_run4_c3  | 9B      | P2       |     0.1675 |    0.1375 |    0.2    |     0     |           0 |                 32 |     52.53 | 9B_P2_run4_c3  |
| 9B_P1_run1_c3  | 9B      | P1       |     0.1675 |    0.1375 |    0.2    |     0     |           0 |                 32 |     14.86 | 9B_P1_run1_c3  |
| 9B_P2_run3_c5  | 9B      | P2       |     0.16   |    0.1375 |    0.175  |     0     |           0 |                 31 |     15.44 | 9B_P2_run3_c5  |
| 9B_P2_run3_c10 | 9B      | P2       |     0.1475 |    0.1    |    0.2    |     0     |           0 |                 30 |     15.16 | 9B_P2_run3_c10 |
| 9B_P3_run1_c5  | 9B      | P3       |     0.14   |    0.1125 |    0.175  |     0     |           0 |                 26 |    101.04 | 9B_P3_run1_c5  |
| 4B_P1_run3_c9  | 4B      | P1       |     0.1375 |    0.1125 |    0.1875 |     0     |           0 |                 28 |     52.97 | 4B_P1_run3_c9  |
| 4B_P1_run2_c7  | 4B      | P1       |     0.1375 |    0.1375 |    0.1375 |   nan     |         nan |                 11 |     13.73 | 4B_P1_run2_c7  |
| 2B_P2_run2_c8  | 2B      | P2       |     0.0763 |    0.025  |    0.125  |     0     |           0 |                 11 |     12.29 | 2B_P2_run2_c8  |
| 2B_P3_run3_c7  | 2B      | P3       |     0.0675 |    0.0375 |    0.125  |     0     |           0 |                 17 |     13.49 | 2B_P3_run3_c7  |
| 9B_P3_run2_c9  | 9B      | P3       |     0.0562 |    0.025  |    0.1    |     0     |           0 |                 16 |     13.88 | 9B_P3_run2_c9  |
| 9B_P3_run4_c7  | 9B      | P3       |     0.0425 |    0      |    0.1625 |     0     |           0 |                 27 |      7.8  | 9B_P3_run4_c7  |
| 9B_P3_run1_c8  | 9B      | P3       |     0.0425 |    0.0375 |    0.0625 |     0     |           0 |                 11 |     13.76 | 9B_P3_run1_c8  |
| 9B_P3_run3_c9  | 9B      | P3       |     0.0425 |    0.0125 |    0.0875 |     0     |           0 |                  9 |     12.23 | 9B_P3_run3_c9  |
| 9B_P3_run2_c4  | 9B      | P3       |     0.0288 |    0.0125 |    0.05   |     0     |           0 |                  9 |     22.56 | 9B_P3_run2_c4  |
| 9B_P1_run3_c8  | 9B      | P1       |     0.02   |    0      |    0.05   |     0     |           0 |                  8 |     18.41 | 9B_P1_run3_c8  |
| 4B_P1_run2_c1  | 4B      | P1       |     0.02   |    0      |    0.05   |     0     |           0 |                  8 |     17    | 4B_P1_run2_c1  |
| 4B_P2_run4_c10 | 4B      | P2       |     0.02   |    0      |    0.175  |     0.001 |           1 |                 16 |     14.52 | 4B_P2_run4_c10 |
| 9B_P1_run2_c8  | 9B      | P1       |     0.0175 |    0      |    0.05   |     0     |           0 |                  8 |     14.06 | 9B_P1_run2_c8  |
| 9B_P2_run5_c6  | 9B      | P2       |     0.01   |    0      |    0.0125 |     0     |           0 |                  1 |     14.18 | 9B_P2_run5_c6  |
| 4B_P2_run3_c1  | 4B      | P2       |     0      |    0      |    0      |     0     |           0 |                  0 |     14.08 | 4B_P2_run3_c1  |
| 9B_P1_run1_c1  | 9B      | P1       |     0      |    0      |    0      |     0     |           0 |                  0 |     15.11 | 9B_P1_run1_c1  |
| 4B_P3_run5_c6  | 4B      | P3       |     0      |    0      |    0      |     0     |           0 |                  0 |     14.26 | 4B_P3_run5_c6  |
| 9B_P3_run5_c1  | 9B      | P3       |     0      |    0      |    0      |     0     |           0 |                  0 |      7.27 | 9B_P3_run5_c1  |
| 4B_P3_run1_c4  | 4B      | P3       |     0      |    0      |    0      |     0     |           0 |                  0 |     15.08 | 4B_P3_run1_c4  |

## Unions

| set                                     |   n_mrs |   mdr_mean |   mdr_min |   mdr_max |   mutants_detected |
|:----------------------------------------|--------:|-----------:|----------:|----------:|-------------------:|
| nine baselines (RQ2)                    |       9 |     0.975  |    0.975  |    0.975  |                 78 |
| baselines without FP on held-out suites |       7 |     0.5925 |    0.525  |    0.7125 |                 65 |
| all valid LLM MRs                       |      82 |     0.825  |    0.6625 |    0.9875 |                 80 |
| LLM MRs, model 2B                       |       6 |     0.5138 |    0.45   |    0.6375 |                 61 |
| LLM MRs, model 4B                       |      19 |     0.5887 |    0.4125 |    0.8625 |                 75 |
| LLM MRs, model 9B                       |      57 |     0.76   |    0.6125 |    0.9875 |                 80 |
| LLM MRs, prompt P1                      |      30 |     0.745  |    0.575  |    0.9875 |                 80 |
| LLM MRs, prompt P2                      |      28 |     0.6175 |    0.4625 |    0.85   |                 72 |
| LLM MRs, prompt P3                      |      24 |     0.6912 |    0.575  |    0.9875 |                 80 |
| nine baselines + all LLM MRs            |      91 |     1      |    1      |    1      |                 80 |

## Negative rule

Median held-out MDR of the 9 RQ2 baselines: **0.1825** (condition (1) needs every LLM MR below 0.0825).
- Condition (1) holds: **False**; LLM MRs not more than 0.1 below: 2B_P1_run4_c7, 2B_P2_run5_c5, 2B_P3_run2_c1, 2B_P3_run2_c3, 4B_P1_run1_c5, 4B_P1_run2_c2, 4B_P1_run2_c3, 4B_P1_run2_c4, 4B_P1_run2_c7, 4B_P1_run3_c9, 4B_P1_run5_c10, 4B_P1_run5_c2, 4B_P1_run5_c6, 4B_P2_run2_c9, 4B_P2_run5_c2, 4B_P2_run5_c6, 4B_P2_run5_c8, 4B_P3_run1_c2, 9B_P1_run1_c2, 9B_P1_run1_c3, 9B_P1_run1_c8, 9B_P1_run1_c9, 9B_P1_run2_c10, 9B_P1_run2_c4, 9B_P1_run2_c9, 9B_P1_run3_c1, 9B_P1_run3_c10, 9B_P1_run3_c6, 9B_P1_run3_c7, 9B_P1_run4_c6, 9B_P1_run4_c8, 9B_P1_run4_c9, 9B_P1_run5_c8, 9B_P1_run5_c9, 9B_P2_run1_c1, 9B_P2_run1_c8, 9B_P2_run1_c9, 9B_P2_run2_c7, 9B_P2_run3_c10, 9B_P2_run3_c4, 9B_P2_run3_c5, 9B_P2_run4_c10, 9B_P2_run4_c3, 9B_P2_run4_c4, 9B_P2_run4_c5, 9B_P2_run4_c7, 9B_P2_run5_c1, 9B_P2_run5_c10, 9B_P2_run5_c3, 9B_P2_run5_c4, 9B_P2_run5_c5, 9B_P2_run5_c8, 9B_P2_run5_c9, 9B_P3_run1_c5, 9B_P3_run2_c10, 9B_P3_run2_c2, 9B_P3_run2_c7, 9B_P3_run3_c1, 9B_P3_run3_c2, 9B_P3_run3_c6, 9B_P3_run3_c7, 9B_P3_run4_c1, 9B_P3_run4_c4, 9B_P3_run5_c10, 9B_P3_run5_c2
- Strongest baseline on training mutants: MR1.3. Held-out mutants missed by the other baselines: AFRm_8, NAI_3.
- Condition (2) holds: **False**
  - 2B_P1_run4_c7 detects AFRm_8, NAI_3
  - 2B_P3_run2_c3 detects AFRm_8, NAI_3
  - 9B_P1_run1_c8 detects AFRm_8, NAI_3
  - 9B_P1_run2_c10 detects AFRm_8, NAI_3
  - 9B_P1_run2_c9 detects AFRm_8, NAI_3
  - 9B_P1_run3_c10 detects AFRm_8, NAI_3
  - 9B_P1_run4_c6 detects AFRm_8, NAI_3
  - 9B_P2_run1_c8 detects AFRm_8, NAI_3
  - 9B_P2_run1_c9 detects AFRm_8, NAI_3
  - 9B_P2_run4_c10 detects AFRm_8, NAI_3
  - 9B_P3_run2_c7 detects AFRm_8, NAI_3
  - 9B_P3_run3_c1 detects AFRm_8, NAI_3
  - 9B_P3_run3_c2 detects AFRm_8, NAI_3
  - 9B_P3_run3_c6 detects AFRm_8, NAI_3
  - 9B_P3_run3_c9 detects AFRm_8
  - 9B_P3_run5_c2 detects AFRm_8, NAI_3

**RQ2 negative: no**

## Hard mutants (detected by at most 2 RQ2 baselines on the held-out suites): 24 (detected 2 by 0, 8 by 1, 14 by 2 baselines)

At least 5, so complementarity is also reported on them: 24 of 24 are detected by at least one valid LLM MR (fewest: 6 LLM MRs, median 30).

| mutant   | operator   |   baselines |   llm_mrs |
|:---------|:-----------|------------:|----------:|
| NEB_17   | NEB        |           2 |        30 |
| NEB_7    | NEB        |           2 |        33 |
| NEB_4    | NEB        |           2 |        38 |
| NEB_16   | NEB        |           2 |        32 |
| NEB_1    | NEB        |           2 |        32 |
| NS_3     | NS         |           2 |        31 |
| NS_5     | NS         |           2 |        30 |
| NS_1     | NS         |           2 |        30 |
| NS_20    | NS         |           2 |        30 |
| NAI_17   | NAI        |           1 |         6 |
| NAI_3    | NAI        |           0 |        15 |
| NAI_11   | NAI        |           1 |         6 |
| LD_2     | LD         |           2 |        30 |
| LD_4     | LD         |           1 |         6 |
| LD_3     | LD         |           2 |        30 |
| LD_13    | LD         |           2 |        30 |
| LD_17    | LD         |           2 |        30 |
| LD_20    | LD         |           1 |         6 |
| AFRm_8   | AFRm       |           0 |        16 |
| AFRm_14  | AFRm       |           2 |        17 |
| LAm_4    | LAm        |           1 |         6 |
| LAm_10   | LAm        |           1 |         6 |
| LAm_6    | LAm        |           1 |         6 |
| LAm_12   | LAm        |           1 |         6 |

## Duplicates (Jaccard similarity >= 0.9 of detected mutants)

82 distinct LLM code, 49 distinct detection profiles. **13 LLM MRs duplicate a baseline** (7 nearest to MR1.2, 3 nearest to MR5, 2 nearest to MR1.1, 1 nearest to MR2); 52 duplicate another LLM MR. On (mutant, suite) pairs, a stricter secondary measure, 4 duplicate a baseline (4B_P1_run2_c7, 9B_P1_run5_c8, 9B_P2_run3_c4, 9B_P2_run5_c1).

| mr             | nearest_llm    |   jaccard_llm | nearest_baseline   |   jaccard_baseline | nearest_llm_pairs   |   jaccard_llm_pairs | nearest_baseline_pairs   |   jaccard_baseline_pairs | duplicates_baseline   |   mutants_detected |   pairs_detected |
|:---------------|:---------------|--------------:|:-------------------|-------------------:|:--------------------|--------------------:|:-------------------------|-------------------------:|:----------------------|-------------------:|-----------------:|
| 2B_P1_run4_c7  | 9B_P3_run2_c7  |        0.7321 | MR5                |             0.54   | 9B_P3_run2_c7       |              0.7921 | MR1.3                    |                   0.4348 | False                 |                 44 |              323 |
| 2B_P2_run2_c8  | 4B_P2_run5_c8  |        0.4583 | MR3.3              |             0.5882 | 4B_P2_run5_c8       |              0.3471 | MR3.2                    |                   0.3529 | False                 |                 11 |               61 |
| 2B_P2_run5_c5  | 9B_P1_run5_c8  |        0.7941 | MR3.2              |             0.7586 | 9B_P3_run4_c4       |              0.8486 | MR5                      |                   0.801  | False                 |                 29 |              174 |
| 2B_P3_run2_c1  | 9B_P2_run5_c8  |        0.9688 | MR5                |             0.8824 | 9B_P2_run5_c8       |              0.8469 | MR5                      |                   0.7525 | False                 |                 31 |              166 |
| 2B_P3_run2_c3  | 9B_P2_run1_c9  |        0.7143 | MR1.3              |             0.4483 | 9B_P2_run1_c8       |              0.8187 | MR3.3                    |                   0.4524 | False                 |                 28 |              178 |
| 2B_P3_run3_c7  | 9B_P3_run1_c8  |        0.3333 | MR3.1              |             0.3214 | 9B_P3_run2_c9       |              0.375  | MR4                      |                   0.25   | False                 |                 17 |               54 |
| 4B_P1_run1_c5  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 4B_P1_run2_c1  | 9B_P1_run3_c8  |        1      | MR3.1              |             0.2174 | 9B_P1_run3_c8       |              1      | MR4                      |                   0.0808 | False                 |                  8 |               16 |
| 4B_P1_run2_c2  | 9B_P3_run4_c1  |        0.746  | MR1.2              |             0.6912 | 4B_P1_run3_c9       |              0.3757 | MR3.3                    |                   0.3039 | False                 |                 47 |              139 |
| 4B_P1_run2_c3  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 4B_P1_run2_c4  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 4B_P1_run2_c7  | 9B_P3_run3_c7  |        0.2683 | MR2                |             1      | 9B_P1_run1_c8       |              0.386  | MR2                      |                   1      | True                  |                 11 |              110 |
| 4B_P1_run3_c9  | 2B_P3_run2_c1  |        0.6389 | MR3.2              |             0.6129 | 9B_P2_run3_c10      |              0.471  | MR3.3                    |                   0.4451 | False                 |                 28 |              110 |
| 4B_P1_run5_c10 | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 4B_P1_run5_c2  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 4B_P1_run5_c6  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 4B_P2_run2_c9  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 4B_P2_run3_c1  | 9B_P3_run5_c1  |        1      | MR5                |             0      | 9B_P3_run5_c1       |              1      | MR5                      |                   0      | False                 |                  0 |                0 |
| 4B_P2_run4_c10 | 4B_P1_run2_c2  |        0.2857 | MR1.2              |             0.2353 | 9B_P3_run4_c7       |              0.0204 | MR1.2                    |                   0.0236 | False                 |                 16 |               16 |
| 4B_P2_run5_c2  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 4B_P2_run5_c6  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 4B_P2_run5_c8  | 9B_P3_run4_c4  |        0.96   | MR3.2              |             0.7692 | 9B_P3_run4_c4       |              0.9882 | MR5                      |                   0.8836 | False                 |                 24 |              168 |
| 4B_P3_run1_c2  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 4B_P3_run1_c4  | 9B_P3_run5_c1  |        1      | MR5                |             0      | 9B_P3_run5_c1       |              1      | MR5                      |                   0      | False                 |                  0 |                0 |
| 4B_P3_run5_c6  | 9B_P3_run5_c1  |        1      | MR5                |             0      | 9B_P3_run5_c1       |              1      | MR5                      |                   0      | False                 |                  0 |                0 |
| 9B_P1_run1_c1  | 9B_P3_run5_c1  |        1      | MR5                |             0      | 9B_P3_run5_c1       |              1      | MR5                      |                   0      | False                 |                  0 |                0 |
| 9B_P1_run1_c2  | 9B_P2_run5_c5  |        1      | MR1.2              |             0.9265 | 9B_P2_run5_c5       |              1      | MR5                      |                   0.6431 | True                  |                 63 |              277 |
| 9B_P1_run1_c3  | 9B_P2_run4_c3  |        1      | MR1.3              |             0.5714 | 9B_P2_run4_c3       |              1      | MR5                      |                   0.4839 | False                 |                 32 |              134 |
| 9B_P1_run1_c8  | 9B_P3_run2_c7  |        1      | MR1.3              |             0.6515 | 9B_P3_run2_c7       |              0.7961 | MR2                      |                   0.386  | False                 |                 53 |              285 |
| 9B_P1_run1_c9  | 9B_P1_run3_c1  |        0.7857 | MR5                |             0.7561 | 9B_P1_run2_c4       |              0.7842 | MR5                      |                   0.7306 | False                 |                 39 |              236 |
| 9B_P1_run2_c10 | 9B_P3_run5_c2  |        1      | MR4                |             0.4138 | 9B_P3_run5_c2       |              1      | MR3.3                    |                   0.4395 | False                 |                 25 |              194 |
| 9B_P1_run2_c4  | 9B_P3_run4_c4  |        0.9259 | MR5                |             0.7143 | 9B_P3_run4_c4       |              0.866  | MR5                      |                   0.785  | False                 |                 27 |              194 |
| 9B_P1_run2_c8  | 9B_P1_run3_c8  |        1      | MR3.1              |             0.2174 | 9B_P1_run3_c8       |              0.875  | MR4                      |                   0.0714 | False                 |                  8 |               14 |
| 9B_P1_run2_c9  | 9B_P3_run5_c2  |        0.7667 | MR3.3              |             0.4667 | 9B_P3_run5_c2       |              0.8584 | MR1.3                    |                   0.4835 | False                 |                 28 |              213 |
| 9B_P1_run3_c1  | 9B_P2_run5_c1  |        0.8158 | MR5                |             0.7692 | 9B_P2_run5_c1       |              0.8398 | MR5                      |                   0.839  | False                 |                 36 |              189 |
| 9B_P1_run3_c10 | 9B_P3_run5_c2  |        1      | MR4                |             0.4138 | 9B_P3_run5_c2       |              1      | MR3.3                    |                   0.4395 | False                 |                 25 |              194 |
| 9B_P1_run3_c6  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 9B_P1_run3_c7  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 9B_P1_run3_c8  | 9B_P1_run2_c8  |        1      | MR3.1              |             0.2174 | 4B_P1_run2_c1       |              1      | MR4                      |                   0.0808 | False                 |                  8 |               16 |
| 9B_P1_run4_c6  | 9B_P3_run2_c7  |        1      | MR1.3              |             0.6515 | 9B_P3_run2_c7       |              1      | MR1.3                    |                   0.4949 | False                 |                 53 |              358 |
| 9B_P1_run4_c8  | 9B_P2_run5_c4  |        0.9714 | MR1.1              |             0.9714 | 9B_P2_run5_c4       |              0.8975 | MR5                      |                   0.6208 | True                  |                 68 |              295 |
| 9B_P1_run4_c9  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 9B_P1_run5_c8  | 9B_P2_run5_c8  |        0.9394 | MR5                |             0.9118 | 9B_P2_run3_c4       |              0.9531 | MR5                      |                   0.9534 | True                  |                 32 |              189 |
| 9B_P1_run5_c9  | 2B_P3_run2_c1  |        0.8378 | MR5                |             0.75   | 9B_P1_run5_c8       |              0.8018 | MR5                      |                   0.7973 | False                 |                 37 |              211 |
| 9B_P2_run1_c1  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 9B_P2_run1_c8  | 9B_P3_run3_c1  |        0.8947 | MR3.3              |             0.5217 | 9B_P3_run3_c2       |              0.8788 | MR3.3                    |                   0.4894 | False                 |                 19 |              153 |
| 9B_P2_run1_c9  | 9B_P2_run4_c10 |        0.8696 | MR3.3              |             0.44   | 9B_P2_run1_c8       |              0.7904 | MR3.3                    |                   0.4293 | False                 |                 20 |              146 |
| 9B_P2_run2_c7  | 2B_P2_run5_c5  |        0.697  | MR3.2              |             0.75   | 9B_P3_run4_c4       |              0.7968 | MR5                      |                   0.7624 | False                 |                 27 |              168 |
| 9B_P2_run3_c10 | 9B_P2_run2_c7  |        0.5    | MR5                |             0.4651 | 4B_P1_run3_c9       |              0.471  | MR3.3                    |                   0.4    | False                 |                 30 |              118 |
| 9B_P2_run3_c4  | 9B_P3_run4_c4  |        0.8929 | MR5                |             0.7941 | 9B_P1_run5_c8       |              0.9531 | MR5                      |                   0.9278 | False                 |                 28 |              186 |
| 9B_P2_run3_c5  | 9B_P2_run4_c3  |        0.9688 | MR1.3              |             0.5536 | 9B_P2_run4_c3       |              0.9552 | MR5                      |                   0.4562 | False                 |                 31 |              128 |
| 9B_P2_run4_c10 | 9B_P2_run1_c9  |        0.8696 | MR3.1              |             0.4333 | 2B_P3_run2_c3       |              0.8032 | MR3.3                    |                   0.4187 | False                 |                 23 |              161 |
| 9B_P2_run4_c3  | 9B_P1_run1_c3  |        1      | MR1.3              |             0.5714 | 9B_P1_run1_c3       |              1      | MR5                      |                   0.4839 | False                 |                 32 |              134 |
| 9B_P2_run4_c4  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 9B_P2_run4_c5  | 9B_P2_run5_c5  |        1      | MR1.2              |             0.9265 | 9B_P2_run5_c5       |              1      | MR5                      |                   0.6431 | True                  |                 63 |              277 |
| 9B_P2_run4_c7  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 9B_P2_run5_c1  | 9B_P2_run5_c8  |        0.8571 | MR5                |             0.9412 | 9B_P1_run5_c8       |              0.9436 | MR5                      |                   0.9688 | True                  |                 33 |              190 |
| 9B_P2_run5_c10 | 9B_P2_run5_c5  |        1      | MR1.2              |             0.9265 | 9B_P2_run5_c5       |              1      | MR5                      |                   0.6431 | True                  |                 63 |              277 |
| 9B_P2_run5_c3  | 9B_P3_run4_c1  |        1      | MR1.2              |             0.9265 | 9B_P3_run4_c1       |              1      | MR5                      |                   0.7077 | True                  |                 63 |              256 |
| 9B_P2_run5_c4  | 9B_P1_run4_c8  |        0.9714 | MR1.1              |             1      | 9B_P1_run4_c8       |              0.8975 | MR1.3                    |                   0.6217 | True                  |                 70 |              316 |
| 9B_P2_run5_c5  | 9B_P2_run5_c10 |        1      | MR1.2              |             0.9265 | 9B_P2_run5_c10      |              1      | MR5                      |                   0.6431 | True                  |                 63 |              277 |
| 9B_P2_run5_c6  | 4B_P1_run2_c7  |        0.0909 | MR2                |             0.0909 | 4B_P1_run2_c7       |              0.0727 | MR2                      |                   0.0727 | False                 |                  1 |                8 |
| 9B_P2_run5_c8  | 2B_P3_run2_c1  |        0.9688 | MR5                |             0.9118 | 9B_P1_run5_c8       |              0.8966 | MR5                      |                   0.8824 | True                  |                 32 |              196 |
| 9B_P2_run5_c9  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 9B_P3_run1_c5  | 2B_P3_run2_c1  |        0.6765 | MR5                |             0.6389 | 9B_P2_run4_c3       |              0.5185 | MR3.2                    |                   0.5    | False                 |                 26 |              112 |
| 9B_P3_run1_c8  | 9B_P3_run2_c4  |        0.8182 | MR4                |             0.4211 | 9B_P3_run2_c4       |              0.6765 | MR4                      |                   0.25   | False                 |                 11 |               34 |
| 9B_P3_run2_c10 | 9B_P3_run4_c1  |        1      | MR1.2              |             0.9265 | 9B_P3_run4_c1       |              1      | MR5                      |                   0.7077 | True                  |                 63 |              256 |
| 9B_P3_run2_c2  | 9B_P3_run5_c10 |        1      | MR1.2              |             0.8676 | 9B_P3_run5_c10      |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 9B_P3_run2_c4  | 9B_P3_run1_c8  |        0.8182 | MR3.1              |             0.3182 | 9B_P3_run1_c8       |              0.6765 | MR4                      |                   0.1753 | False                 |                  9 |               23 |
| 9B_P3_run2_c7  | 9B_P1_run4_c6  |        1      | MR1.3              |             0.6515 | 9B_P1_run4_c6       |              1      | MR1.3                    |                   0.4949 | False                 |                 53 |              358 |
| 9B_P3_run2_c9  | 9B_P3_run1_c8  |        0.5882 | MR3.3              |             0.4545 | 9B_P3_run1_c8       |              0.4107 | MR4                      |                   0.2593 | False                 |                 16 |               45 |
| 9B_P3_run3_c1  | 9B_P2_run1_c8  |        0.8947 | MR3.3              |             0.4348 | 9B_P2_run1_c8       |              0.8599 | MR3.3                    |                   0.4536 | False                 |                 17 |              139 |
| 9B_P3_run3_c2  | 9B_P2_run1_c8  |        0.7917 | MR4                |             0.4286 | 9B_P2_run1_c8       |              0.8788 | MR3.3                    |                   0.4639 | False                 |                 24 |              157 |
| 9B_P3_run3_c6  | 9B_P3_run5_c2  |        1      | MR4                |             0.4138 | 9B_P3_run5_c2       |              1      | MR3.3                    |                   0.4395 | False                 |                 25 |              194 |
| 9B_P3_run3_c7  | 2B_P1_run4_c7  |        0.7    | MR5                |             0.5417 | 9B_P3_run2_c7       |              0.6667 | MR5                      |                   0.5224 | False                 |                 41 |              322 |
| 9B_P3_run3_c9  | 9B_P3_run3_c1  |        0.5294 | MR1.3              |             0.1404 | 9B_P3_run3_c1       |              0.227  | MR1.3                    |                   0.0773 | False                 |                  9 |               34 |
| 9B_P3_run4_c1  | 9B_P3_run2_c10 |        1      | MR1.2              |             0.9265 | 9B_P3_run2_c10      |              1      | MR5                      |                   0.7077 | True                  |                 63 |              256 |
| 9B_P3_run4_c4  | 4B_P2_run5_c8  |        0.96   | MR5                |             0.7576 | 4B_P2_run5_c8       |              0.9882 | MR5                      |                   0.8737 | False                 |                 25 |              168 |
| 9B_P3_run4_c7  | 9B_P1_run5_c9  |        0.4222 | MR1.3              |             0.4821 | 9B_P3_run1_c5       |              0.058  | MR1.3                    |                   0.0773 | False                 |                 27 |               34 |
| 9B_P3_run5_c1  | 9B_P1_run1_c1  |        1      | MR5                |             0      | 9B_P1_run1_c1       |              1      | MR5                      |                   0      | False                 |                  0 |                0 |
| 9B_P3_run5_c10 | 9B_P3_run2_c2  |        1      | MR1.2              |             0.8676 | 9B_P3_run2_c2       |              1      | MR5                      |                   0.6423 | False                 |                 59 |              262 |
| 9B_P3_run5_c2  | 9B_P3_run3_c6  |        1      | MR4                |             0.4138 | 9B_P3_run3_c6       |              1      | MR3.3                    |                   0.4395 | False                 |                 25 |              194 |

## Execution cost (seconds in transform + score per MR over the held-out evaluation, all in the sandbox)

| kind     |   count |   median |   min |   max |
|:---------|--------:|---------:|------:|------:|
| baseline |       9 |     14.1 |  13.1 |  15.7 |
| llm      |      82 |     14.2 |   7.2 | 192.5 |
