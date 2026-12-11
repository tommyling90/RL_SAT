# Study: benchmarks_hard

budget=30000 depth=10 lbd=7 rnd-freq=0.01 solver seeds=[1, 2, 3, 4, 5]

Best on validation: `lbd_a0.1_g0.9_e0.1_d10_l7_p-10_A3` epoch 8 (val PAR-2 12627 vs First-UIP 13698)
Final tables: seeds [101, 102, 103, 104, 105]

## Test: test

Mean ± std over solver seeds (and over the final tables for RL). Ratio > 1 = fewer conflicts than First-UIP.

| policy | solved | PAR-2 conflicts | geomean ratio | wins/losses | median p (per run) | pooled p | Last / all-UIP fraction |
|---|---|---|---|---|---|---|---|
| first_uip | 0.8567 ± 0.022 | 1.516e+04 ± 8.3e+02 | 1 | - | - | - | 0 / 0 |
| last_uip | 0.7867 ± 0.018 | 1.944e+04 ± 5.9e+02 | 0.783 ± 0.051 | 23.6/79.6 | 1.6e-09 | 3e-36 | 1 ± 0 / 0 ± 0 |
| all_uip | 0.865 ± 0.011 | 1.464e+04 ± 4.7e+02 | 1.077 ± 0.098 | 54.2/50.4 | 0.13 | 0.1 | 0 ± 0 / 1 ± 0 |
| RL (final tables) | 0.8413 ± 0.016 | 1.609e+04 ± 1e+03 | 0.9518 ± 0.092 | 40.8/62.9 | 0.033 | 8.8e-24 | 0.3705 ± 0.22 / 0.3548 ± 0.27 |

## All deterministic policies

81 policies (action per state: shallow/low, shallow/high, deep/low, deep/high LBD; F First, L Last, A all-UIP), mean PAR-2 over solver seeds.

| policy | val PAR-2 | test PAR-2 |
|---|---|---|
| First-UIP | 13709 | 15162 |
| Last-UIP | 18697 | 19442 |
| all-UIP | 13320 | 14641 |
| best on val (AAAF) | 12655 | 14696 |
| best on test, optimistic (FFAA) | 13467 | 14563 |

Top 10 on val: AAAF (12655 / 14696), AAFF (13078 / 15241), FAFF (13099 / 14606), AFAF (13142 / 14960), AAFA (13201 / 14797), FFFA (13210 / 15356), AFLA (13293 / 15116), AAAA (13320 / 14641), FAAA (13382 / 15051), AFAA (13423 / 15066)

## Final training runs

## Training

| epoch | mean conflicts | mean reward | Last-UIP fraction | all-UIP fraction | unsolved |
|---|---|---|---|---|---|
| 1 | 9988.6 (+-188.1) | -73564.0 | 0.203 | 0.403 | 23.2 |
| 2 | 10009.7 (+-126.2) | -73886.9 | 0.204 | 0.401 | 24.8 |
| 3 | 9862.7 (+-132.7) | -72675.9 | 0.203 | 0.399 | 25.2 |
| 4 | 10103.4 (+-250.6) | -74439.0 | 0.203 | 0.404 | 25.8 |
| 5 | 10122.1 (+-123.5) | -74661.0 | 0.207 | 0.399 | 27.0 |
| 6 | 10207.9 (+-163.1) | -75349.5 | 0.205 | 0.399 | 25.2 |
| 7 | 9965.6 (+-159.7) | -73450.4 | 0.207 | 0.399 | 25.0 |
| 8 | 9947.0 (+-268.0) | -73425.4 | 0.202 | 0.401 | 25.4 |

Final Q-tables (gap = best Q - second best Q, visits = updates per action):

| run | state | Q values | gap | greedy | visits |
|---|---|---|---|---|---|
| seed_101 | shallow/lowLBD | First -76.2862 / Last -75.5050 / All -75.5798 | 7.48e-02 | Last | 2565674/1676173/2648489 |
| seed_101 | shallow/highLBD | First -76.2078 / Last -77.0834 / All -77.0242 | 8.16e-01 | First | 1315065/657338/1361497 |
| seed_101 | deep/lowLBD | First -76.4707 / Last -80.8412 / All -79.5551 | 3.08e+00 | First | 890832/455930/892706 |
| seed_101 | deep/highLBD | First -80.6780 / Last -71.1648 / All -80.4394 | 9.27e+00 | Last | 1819552/623003/1847603 |
| seed_102 | shallow/lowLBD | First -74.8207 / Last -74.6628 / All -74.8992 | 1.58e-01 | Last | 2568146/1656563/2622837 |
| seed_102 | shallow/highLBD | First -75.2568 / Last -74.9721 / All -74.0875 | 8.85e-01 | All | 1326809/672782/1330604 |
| seed_102 | deep/lowLBD | First -76.6136 / Last -77.8363 / All -77.9445 | 1.22e+00 | First | 879117/455428/910028 |
| seed_102 | deep/highLBD | First -69.0205 / Last -78.8571 / All -79.2040 | 9.84e+00 | First | 1822877/631216/1866179 |
| seed_103 | shallow/lowLBD | First -75.0137 / Last -75.2567 / All -64.7762 | 1.02e+01 | All | 2608666/1652239/2647907 |
| seed_103 | shallow/highLBD | First -72.2895 / Last -76.5394 / All -75.9983 | 3.71e+00 | First | 1338469/682707/1329784 |
| seed_103 | deep/lowLBD | First -76.6193 / Last -77.7327 / All -78.4216 | 1.11e+00 | First | 877758/471889/904567 |
| seed_103 | deep/highLBD | First -80.7755 / Last -79.1040 / All -75.9654 | 3.14e+00 | All | 1844900/635668/1856940 |
| seed_104 | shallow/lowLBD | First -72.0513 / Last -65.1253 / All -73.0884 | 6.93e+00 | Last | 2614620/1703014/2668054 |
| seed_104 | shallow/highLBD | First -73.6352 / Last -74.8530 / All -75.8735 | 1.22e+00 | First | 1348693/665130/1375256 |
| seed_104 | deep/lowLBD | First -74.2334 / Last -81.0808 / All -78.4273 | 4.19e+00 | First | 906209/477631/880075 |
| seed_104 | deep/highLBD | First -77.4257 / Last -78.7823 / All -74.7737 | 2.65e+00 | All | 1850102/632869/1851222 |
| seed_105 | shallow/lowLBD | First -54.0044 / Last -54.2363 / All -50.2006 | 3.80e+00 | All | 2601501/1670471/2635291 |
| seed_105 | shallow/highLBD | First -66.6016 / Last -58.9865 / All -66.7166 | 7.62e+00 | Last | 1362373/670569/1324615 |
| seed_105 | deep/lowLBD | First -69.0834 / Last -62.5112 / All -68.5849 | 6.07e+00 | Last | 874603/477191/912320 |
| seed_105 | deep/highLBD | First -71.3011 / Last -68.6783 / All -66.5031 | 2.18e+00 | All | 1861128/635880/1866904 |

A gap that is tiny compared with |Q| means the agent did not separate the actions; check that greedy actions agree across seeds.

