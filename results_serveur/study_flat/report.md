# Study: benchmarks_flat

budget=30000 depth=73 lbd=22 rnd-freq=0.01 solver seeds=[1, 2, 3, 4, 5]

Best on validation: `lbd_a0.1_g0.9_e0.1_d73_l22_p-10` epoch 7 (val PAR-2 5546 vs First-UIP 6494)
Final tables: seeds [101, 102, 103, 104, 105]

## Test: test

Mean ± std over solver seeds (and over the final tables for RL). Ratio > 1 = fewer conflicts than First-UIP.

| policy | solved | PAR-2 conflicts | geomean ratio | wins/losses | median p (per run) | pooled p | Last / all-UIP fraction |
|---|---|---|---|---|---|---|---|
| first_uip | 0.9633 ± 0.011 | 7574 ± 1.2e+03 | 1 | - | - | - | 0 / 0 |
| last_uip | 0.9333 ± 0.029 | 1.009e+04 ± 1.4e+03 | 0.8281 ± 0.095 | 51.0/67.8 | 0.035 | 1.9e-05 | 1 ± 0 / 0 ± 0 |
| all_uip | 0.9567 ± 0.019 | 7686 ± 1.1e+03 | 1.027 ± 0.11 | 61.8/57.2 | 0.71 | 0.42 | 0 ± 0 / 1 ± 0 |
| RL (final tables) | 0.9627 ± 0.018 | 7828 ± 1.1e+03 | 0.9509 ± 0.1 | 46.3/49.0 | 0.39 | 0.12 | 0.251 ± 0.15 / 0 ± 0 |

## Test: flat200-479

Mean ± std over solver seeds (and over the final tables for RL). Ratio > 1 = fewer conflicts than First-UIP.

| policy | solved | PAR-2 conflicts | geomean ratio | wins/losses | median p (per run) | pooled p | Last / all-UIP fraction |
|---|---|---|---|---|---|---|---|
| first_uip | 1 ± 0 | 683.9 ± 66 | 1 | - | - | - | 0 / 0 |
| last_uip | 1 ± 0 | 814.1 ± 33 | 0.8823 ± 0.1 | 43.6/56.0 | 0.52 | 0.0026 | 1 ± 0 / 0 ± 0 |
| all_uip | 1 ± 0 | 607.8 ± 71 | 1.138 ± 0.14 | 55.0/44.6 | 0.25 | 0.0056 | 0 ± 0 / 1 ± 0 |
| RL (final tables) | 1 ± 0 | 708.3 ± 75 | 0.9787 ± 0.065 | 14.0/16.4 | 0.64 | 0.018 | 0.2014 ± 0.41 / 0 ± 0 |

## All deterministic policies

81 policies (action per state: shallow/low, shallow/high, deep/low, deep/high LBD; F First, L Last, A all-UIP), mean PAR-2 over solver seeds.

| policy | val PAR-2 | test PAR-2 |
|---|---|---|
| First-UIP | 6703 | 7574 |
| Last-UIP | 10674 | 10089 |
| all-UIP | 6555 | 7686 |
| best on val (ALFF) | 5972 | 6956 |
| best on test, optimistic (FFLF) | 7288 | 6459 |

Top 10 on val: ALFF (5972 / 6956), AFAF (6310 / 7883), AAAA (6555 / 7686), LFAF (6646 / 7875), AAFF (6651 / 8105), LAFA (6684 / 8073), FFFF (6703 / 7574), FAAF (6785 / 7873), ALAF (6793 / 8431), FFFA (6794 / 7904)

## Final training runs

## Training

| epoch | mean conflicts | mean reward | Last-UIP fraction | all-UIP fraction | unsolved |
|---|---|---|---|---|---|
| 1 | 6621.2 (+-455.4) | -174428.0 | 0.358 | 0.000 | 6.4 |
| 2 | 6710.7 (+-400.4) | -177365.5 | 0.355 | 0.000 | 7.2 |
| 3 | 6342.7 (+-495.6) | -166562.7 | 0.359 | 0.000 | 6.6 |
| 4 | 6939.9 (+-579.8) | -183713.5 | 0.355 | 0.000 | 10.0 |
| 5 | 6622.7 (+-352.3) | -174631.8 | 0.360 | 0.000 | 8.0 |
| 6 | 6976.9 (+-395.8) | -183976.7 | 0.355 | 0.000 | 9.0 |
| 7 | 6882.0 (+-682.9) | -181129.8 | 0.360 | 0.000 | 8.8 |

Final Q-tables (gap = best Q - second best Q, visits = updates per action):

| run | state | Q values | gap | greedy | visits |
|---|---|---|---|---|---|
| seed_101 | shallow/lowLBD | First -242.8802 / Last -242.9381 | 5.79e-02 | First | 1824460/1325256 |
| seed_101 | shallow/highLBD | First -261.2425 / Last -253.7424 | 7.50e+00 | Last | 1639188/733429 |
| seed_101 | deep/lowLBD | First -283.4225 / Last -289.5310 | 6.11e+00 | First | 1261052/918601 |
| seed_101 | deep/highLBD | First -276.7209 / Last -301.6300 | 2.49e+01 | First | 1846676/707886 |
| seed_102 | shallow/lowLBD | First -216.0541 / Last -224.5524 | 8.50e+00 | First | 1811656/1314659 |
| seed_102 | shallow/highLBD | First -236.4422 / Last -227.0054 | 9.44e+00 | Last | 1621819/709395 |
| seed_102 | deep/lowLBD | First -226.3579 / Last -215.4890 | 1.09e+01 | Last | 1269742/928783 |
| seed_102 | deep/highLBD | First -200.4744 / Last -244.6872 | 4.42e+01 | First | 1859294/719055 |
| seed_103 | shallow/lowLBD | First -198.8068 / Last -203.9796 | 5.17e+00 | First | 1744349/1281469 |
| seed_103 | shallow/highLBD | First -213.9147 / Last -231.6378 | 1.77e+01 | First | 1581702/682148 |
| seed_103 | deep/lowLBD | First -219.6174 / Last -302.1223 | 8.25e+01 | First | 1197833/865732 |
| seed_103 | deep/highLBD | First -267.6904 / Last -308.0337 | 4.03e+01 | First | 1740008/656191 |
| seed_104 | shallow/lowLBD | First -235.7199 / Last -233.8849 | 1.83e+00 | Last | 1719346/1237257 |
| seed_104 | shallow/highLBD | First -251.3443 / Last -253.5817 | 2.24e+00 | First | 1528366/669849 |
| seed_104 | deep/lowLBD | First -253.1417 / Last -265.2882 | 1.21e+01 | First | 1223474/858692 |
| seed_104 | deep/highLBD | First -233.0038 / Last -287.9631 | 5.50e+01 | First | 1758054/652791 |
| seed_105 | shallow/lowLBD | First -226.0068 / Last -231.1687 | 5.16e+00 | First | 1677109/1221297 |
| seed_105 | shallow/highLBD | First -230.7839 / Last -208.1431 | 2.26e+01 | Last | 1506128/650006 |
| seed_105 | deep/lowLBD | First -223.9022 / Last -232.9454 | 9.04e+00 | First | 1205711/870725 |
| seed_105 | deep/highLBD | First -225.3396 / Last -267.0400 | 4.17e+01 | First | 1755938/675733 |

A gap that is tiny compared with |Q| means the agent did not separate the actions; check that greedy actions agree across seeds.

