# Threshold grid: benchmarks_hard

budget=30000 actions=3 rnd-freq=0.01 solver seeds=[1, 2, 3, 4, 5]

For each (depth, LBD) threshold pair: best of the 81 deterministic policies on val (action per state: shallow/low, shallow/high, deep/low, deep/high LBD; F First, L Last, A all-UIP), then the same policy on test. Mean PAR-2 over solver seeds; paired changes over per-instance means (negative = fewer conflicts), bootstrap 95 % CI, Wilcoxon p.

## Test: test

| depth | LBD | policy | val PAR-2 (First / all-UIP) | test PAR-2 | vs First-UIP | vs all-UIP |
|---|---|---|---|---|---|---|
| 7 | 5 | FLAF | 12953 (13709 / 13320) | 15199 | +0.2 % [-3.5, +4.5], p=0.66 | +3.8 % [-0.3, +9.2], p=0.056 |
| 7 | 6 | FLAF | 12997 (13709 / 13320) | 15140 | -0.1 % [-2.9, +2.7], p=0.73 | +3.4 % [-1.2, +8.8], p=0.12 |
| 7 | 8 | AFFF | 13219 (13709 / 13320) | 14495 | -4.4 % [-8.0, -1.1], p=0.11 | -1.0 % [-5.2, +3.3], p=0.55 |
| 9 | 5 | FAAA | 12783 (13709 / 13320) | 14563 | -4.0 % [-7.7, -0.2], p=0.039 | -0.5 % [-4.8, +3.8], p=0.38 |
| 9 | 6 | AFAA | 12670 (13709 / 13320) | 14738 | -2.8 % [-6.8, +1.1], p=0.058 | +0.7 % [-3.1, +5.1], p=0.81 |
| 9 | 8 | ALFA | 12621 (13709 / 13320) | 15060 | -0.7 % [-5.0, +4.0], p=0.28 | +2.9 % [-1.1, +7.1], p=0.4 |
| 11 | 5 | AAFA | 12690 (13709 / 13320) | 15053 | -0.7 % [-4.8, +3.0], p=0.4 | +2.8 % [-1.2, +7.1], p=0.19 |
| 11 | 6 | AAFA | 12976 (13709 / 13320) | 15043 | -0.8 % [-4.5, +3.2], p=0.2 | +2.7 % [-1.4, +7.6], p=0.8 |
| 11 | 8 | FFAF | 12765 (13709 / 13320) | 14922 | -1.6 % [-5.3, +2.2], p=0.025 | +1.9 % [-2.4, +6.9], p=0.79 |

all-UIP vs First-UIP on test: -3.4 % [-7.4, +0.3], p=0.025
