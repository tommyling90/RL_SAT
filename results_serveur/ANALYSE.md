# Analyse des études `benchmarks_hard` et `benchmarks_flat`

Sources : `study_hard/report.md`, `study_flat/report.md` et `python3 scripts/paired_stats.py results_serveur`.

## Protocole

- **Agent** : Q-learning tabulaire, 4 états (profondeur du conflit > seuil, LBD de la clause précédente > seuil). Les actions sont First-UIP (F) et Last-UIP (L), plus la réduction all-UIP (A) pour 3 actions.
- **Sélection des hyperparamètres sur `val`** : 24 configurations (récompense `conflict` / `lbd` / `backjump`, α ∈ {0.01, 0.1}, γ ∈ {0.9, 0.99}, ε = 0.1, 2 ou 3 actions), 3 graines d'entraînement, 10 epochs, et choix de la meilleure epoch.
- **Entraînement final** : la meilleure configuration est réentraînée avec 5 nouvelles graines (101 à 105).
- **Évaluation** : sur `test`, avec 5 graines du solveur (`-rnd-freq 0.01`) et un budget de 30 000 conflits. Les instances non résolues comptent pour 60 000 conflits (PAR-2).
- **Statistiques** : pour chaque instance, on fait la moyenne sur les 5 graines, puis on compare les politiques sur les mêmes instances :
  - un intervalle de confiance à 95 % sur la variation du PAR-2 (bootstrap sur les instances) ;
  - un test de Wilcoxon apparié.

  Pour le RL, on fait la moyenne sur les 5 tables × 5 graines.

Les configurations retenues sur `val` sont les suivantes :

| Étude | Configuration | Epoch | PAR-2 val (vs First-UIP) |
|---|---|---|---|
| hard (3-SAT aléatoire, 150-200 var.) | récompense `lbd`, α=0.1, γ=0.9, ε=0.1, **3 actions** | 8 | 12 627 (vs 13 698, −7.8 %) |
| flat (coloration de graphes, 300-402 sommets) | récompense `lbd`, α=0.1, γ=0.9, ε=0.1, **2 actions** | 7 | 5 546 (vs 6 494, −14.6 %) |

## Résultats sur `test`

Variation du PAR-2 par rapport à First-UIP : **négative = moins de conflits = mieux**.

### 3-SAT aléatoire (`benchmarks_hard/test`, 120 instances)

| Politique | Résolues | PAR-2 | Variation [IC 95 %] | Wilcoxon p |
|---|---|---|---|---|
| First-UIP | 85.7 % | 15 162 | — | — |
| Last-UIP | 78.7 % | 19 442 | **+28.2 %** [+19.7, +38.9] | 3·10⁻¹⁴ |
| all-UIP | 86.5 % | 14 641 | −3.4 % [−7.4, +0.3] | 0.025 |
| Politique statique retenue sur val (AAAF) | — | 14 696 | −3.1 % [−6.9, +0.8] | 0.005 |
| **RL (tables finales)** | 84.1 % | 16 094 | **+6.1 %** [+3.9, +8.8] | 2·10⁻⁸ |

### Coloration de graphes générée (`benchmarks_flat/test`, 120 instances)

| Politique | Résolues | PAR-2 | Variation [IC 95 %] | Wilcoxon p |
|---|---|---|---|---|
| First-UIP | 96.3 % | 7 574 | — | — |
| Last-UIP | 93.3 % | 10 089 | **+33.2 %** [+16.6, +53.4] | 2·10⁻⁴ |
| all-UIP | 95.7 % | 7 686 | +1.5 % [−16.7, +25.2] | 0.83 |
| Politique statique retenue sur val (ALFF) | — | 6 956 | −8.2 % [−19.7, +5.5] | 0.36 |
| **RL (tables finales)** | 96.3 % | 7 828 | +3.4 % [−6.7, +15.2] | 0.13 |

### Transfert vers SATLIB (`flat200-479`, 100 instances, politique entraînée sur `benchmarks_flat`)

| Politique | PAR-2 | Variation [IC 95 %] | Wilcoxon p |
|---|---|---|---|
| First-UIP | 684 | — | — |
| Last-UIP | 814 | **+19.0 %** [+6.7, +32.9] | 0.016 |
| all-UIP | 608 | **−11.1 %** [−20.4, −1.1] | 0.023 |
| RL (tables finales) | 708 | +3.6 % [−0.8, +8.6] | 0.053 |

Toutes les instances sont résolues.

## Ce que l'agent a appris

**Aucun apprentissage au fil des epochs.** Le nombre moyen de conflits par epoch reste stable :
- hard : 9 989 à l'epoch 1, 9 947 à l'epoch 8 ;
- flat : 6 621 à l'epoch 1, 6 882 à l'epoch 7.

**Les tables ne s'accordent pas d'une graine d'entraînement à l'autre.** Action gloutonne de chaque état dans les 5 tables finales :

| État | hard (3 actions) | flat (2 actions) |
|---|---|---|
| peu profond, LBD bas | L L A L A | F F F L F |
| peu profond, LBD haut | F A F F L | L L F F L |
| profond, LBD bas | F F F F L | F L F F F |
| profond, LBD haut | L F A A A | F F F F F |

Sur hard, aucun état ne fait l'unanimité. De plus, les tables finales choisissent Last-UIP dans 37 % des conflits en moyenne au test, alors que c'est clairement la pire coupe. Sur flat, les tables s'accordent davantage, mais le gain n'est pas significatif.

## Les politiques statiques

Les 81 politiques déterministes (une action fixe par état) couvrent tout ce qu'une Q-table gelée peut faire. Elles servent de borne pour ce que l'apprentissage pouvait atteindre.

**Sur hard, le classement est stable entre `val` et `test`** (corrélation de Spearman de 0.90). Une bonne politique est donc identifiable. Mais la meilleure sur `val`, AAAF, revient en pratique à « all-UIP presque partout ». Elle ne fait pas mieux qu'all-UIP partout : +0.4 % [−4.0, +5.6], p = 0.25. **L'état (profondeur, LBD) n'apporte rien au-delà de cette règle simple.**

**Sur flat, le classement est peu stable** (Spearman de 0.37). Le gain de 8 % d'ALFF n'est pas significatif. La meilleure politique sur `test` (FFLF, −15 %) fait même moins bien que First-UIP sur `val` (7 288 contre 6 703).

## Sensibilité aux seuils de l'état

Source : `grid_hard/report.md`, `grid_flat/report.md` (`scripts/threshold_grid.py`).

Grille 3 × 3 formée des quartiles de la profondeur et du LBD (traces d'une politique aléatoire) : profondeur 7/9/11 et LBD 5/6/8 pour hard, profondeur 56/62/70 et LBD 11/19/31 pour flat. Pour chaque paire, la meilleure des 81 politiques sur `val` (5 graines) est évaluée sur `test`.

| | Gain sur `val` vs all-UIP | Même politique sur `test` vs all-UIP |
|---|---|---|
| hard | −0.8 à −5.3 % (9 paires sur 9) | −1.0 à +3.8 %, aucun significatif |
| flat | −0.1 à −13.7 % (9 paires sur 9) | −10.3 à +1.9 %, aucun significatif |

- Le gain sur `val` ne prédit pas celui sur `test` (Spearman entre paires : −0.10 pour hard, 0.38 pour flat).
- En choisissant aussi la paire sur `val` : +2.9 % (hard, 9/8, ALFA) et −0.2 % (flat, 56/31, FLAF) par rapport à all-UIP.
- Sur SATLIB flat200, plusieurs politiques se réduisent à all-UIP partout (recherches moins profondes) ; aucune ne fait significativement mieux qu'all-UIP.

**Le choix des seuils ne change pas la conclusion** : avec l'état (profondeur, LBD), aucune politique adaptative ne bat all-UIP partout.

## Conclusions

1. **Le choix de la coupe a un effet réel et mesurable.** Last-UIP coûte de 19 à 33 % de conflits en plus sur les trois ensembles, de façon très significative. all-UIP fait un peu mieux que First-UIP sur le 3-SAT aléatoire (−3.4 %, à la limite de la significativité) et sur les instances SATLIB (−11 %, significatif). Sur les graphes générés, l'écart est nul. Ces résultats sont cohérents avec Feng & Bacchus (2020).

2. **Le Q-learning tabulaire n'apprend pas de politique utile.** Il fait même pire que First-UIP sur le 3-SAT aléatoire (+6.1 %, p = 2·10⁻⁸), parce qu'il garde Last-UIP dans plus d'un tiers des conflits. Ailleurs, son effet n'est pas significatif. Les tables diffèrent d'une graine à l'autre, et les courbes d'apprentissage restent plates.

3. **Le gain mesuré sur la validation est un artefact de sélection.** On a retenu la meilleure parmi 240 combinaisons de configuration et d’epoch : c'est la « malédiction du gagnant ». Les gains de −7.8 % (hard) et −14.6 % (flat) sur `val` deviennent +6.1 % et +3.4 % sur `test`. Il faut donc toujours un ensemble de test séparé, et plusieurs graines du solveur, car un seul run varie de ±3 à 18 %.

4. **Pourquoi l'agent échoue :**
   - **L'état est trop pauvre** : la meilleure politique statique se résume à « all-UIP partout ».
   - **La récompense est très bruitée**, et l'effet d'une coupe se dilue sur des milliers de conflits suivants.
   - **Le solveur est chaotique** : une petite différence change toute la suite de la recherche.

   Le signal à apprendre est plus petit que le bruit.

**Réponse à la question du projet :** avec un état (profondeur, LBD) à 4 valeurs, une politique de sélection de coupe apprise par Q-learning ne fait pas mieux que la meilleure règle fixe. Cette règle est d'appliquer la réduction all-UIP à chaque conflit, ce qui donne un gain modeste mais reproductible. Le gain possible vient du choix de la coupe elle-même, pas de son adaptation à l'état.

## Limites

- Le budget est compté en conflits, pas en temps. all-UIP ajoute un peu de calcul à chaque conflit, ce qu'une comparaison en temps devrait vérifier (`mean_solve_wall_seconds` dans `summary.csv`).
- Deux familles d'instances seulement, toutes satisfiables pour flat.
- Pistes : un état plus riche (LBD de la clause candidate pour chaque coupe, taux de restarts), ou une approche de type bandit par instance plutôt que par conflit.
