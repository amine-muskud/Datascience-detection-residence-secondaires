# Résultats

Source des courbes : Enedis open data (RES2-6-9.csv). 500 logements, 364 jours.

## 1. Clustering sur les vraies courbes

| Méthode | RS trouvées |
|---|---|
| K-Means | 32 |
| GMM | 84 |
| Ward | 37 |
| Règle 7 % | 33 |

Accord entre méthodes (indice de Rand ajusté, 1 = mêmes groupes) :

|  | K-Means | GMM | Ward | Règle 7 % |
|---|---|---|---|---|
| K-Means | 1.00 | 0.44 | 0.77 | 0.94 |
| GMM | 0.44 | 1.00 | 0.50 | 0.45 |
| Ward | 0.77 | 0.50 | 1.00 | 0.83 |
| Règle 7 % | 0.94 | 0.45 | 0.83 | 1.00 |

Stabilité de K-Means sur des tirages avec remise :

| RS sur toutes les données | Médiane par tirage | 5 % des tirages sous | 5 % des tirages au-dessus | Tirages qui coupent ailleurs | RS dans 95 % des tirages | RS K-Means instables |
|---|---|---|---|---|---|---|
| 32 | 32 | 19 | 37 | 0.07 | 18 | 14 |

Silhouette selon le nombre de groupes :

| k | Silhouette |
|---|---|
| 2 | 0.67 |
| 3 | 0.35 |
| 4 | 0.36 |
| 5 | 0.32 |
| 6 | 0.32 |
| 7 | 0.27 |
| 8 | 0.28 |

Contrôle de circularité, classifieurs entraînés sur les étiquettes K-Means :

| Modèle | Précision | Rappel | F1 |
|---|---|---|---|
| Régression logistique | 0.97 | 1.00 | 0.98 |
| Random Forest | 0.91 | 1.00 | 0.96 |
| Réseau de neurones | 0.97 | 0.97 | 0.97 |
| Arbre à une seule question | 0.91 | 0.97 | 0.94 |

## 2. Banc d'essai avec RS cachées dans de vraies courbes

5 bancs, 416 logements par banc dont 33 RS.

| Famille | Méthode | Précision | Rappel | F1 | PR-AUC | RS prédites |
|---|---|---|---|---|---|---|
| non supervisée | K-Means, variables d'activité | 0.69 ± 0.29 | 0.19 ± 0.03 | 0.30 ± 0.06 |  | 11 |
| non supervisée | GMM, variables d'activité | 0.49 ± 0.17 | 0.22 ± 0.06 | 0.31 ± 0.09 |  | 16 |
| non supervisée | Règle 7 % de jours à zéro | 0.46 ± 0.16 | 0.19 ± 0.03 | 0.27 ± 0.06 | 0.25 ± 0.03 | 15 |
| non supervisée | K-Means, variables d'occupation | 0.91 ± 0.10 | 0.57 ± 0.10 | 0.70 ± 0.10 |  | 21 |
| supervisée | Régression logistique, variables d'activité | 0.66 ± 0.06 | 0.93 ± 0.04 | 0.77 ± 0.05 | 0.90 ± 0.04 | 47 |
| supervisée | Random Forest, variables d'activité | 0.77 ± 0.04 | 0.88 ± 0.04 | 0.82 ± 0.01 | 0.89 ± 0.02 | 38 |
| supervisée | Réseau de neurones, variables d'activité | 0.84 ± 0.06 | 0.82 ± 0.06 | 0.83 ± 0.05 | 0.91 ± 0.01 | 32 |
| supervisée | Régression logistique, variables d'occupation | 0.72 ± 0.09 | 0.91 ± 0.06 | 0.80 ± 0.08 | 0.92 ± 0.06 | 42 |
| supervisée | Random Forest, variables d'occupation | 0.85 ± 0.07 | 0.89 ± 0.07 | 0.87 ± 0.05 | 0.94 ± 0.04 | 35 |
| supervisée | Réseau de neurones, variables d'occupation | 0.90 ± 0.07 | 0.84 ± 0.08 | 0.86 ± 0.08 | 0.91 ± 0.06 | 31 |

Part de logements classés RS par catégorie (5 bancs cumulés) :

| Catégorie | K-Means, variables d'activité | K-Means, variables d'occupation | Random Forest, variables d'occupation |
|---|---|---|---|
| RS, compteur coupé | 1.00 | 1.00 | 0.88 |
| RS week-ends et vacances | 0.00 | 0.53 | 0.98 |
| RS l'été | 0.00 | 0.53 | 1.00 |
| RS en location | 0.00 | 0.46 | 0.96 |
| RS presque principale | 0.00 | 0.00 | 0.08 |
| RP avec longue absence | 0.14 | 0.06 | 0.10 |
| RP normale | 0.00 | 0.00 | 0.01 |

Courbe d'apprentissage (Random Forest, variables d'occupation) :

| Étiquettes | Précision | Rappel | F1 |
|---|---|---|---|
| 20 | 0.76 | 0.59 | 0.64 |
| 40 | 0.84 | 0.68 | 0.72 |
| 80 | 0.81 | 0.81 | 0.80 |
| 160 | 0.82 | 0.81 | 0.81 |
| 320 | 0.80 | 0.81 | 0.80 |

## 3. Retour sur les vraies courbes

| Méthode | RS trouvées |
|---|---|
| K-Means, variables d'activité | 32 |
| K-Means, variables d'occupation | 40 |
| Modèle entraîné sur le banc | 13 |

Nombre de méthodes qui votent RS :

| Votes | Logements |
|---|---|
| 0 | 450 |
| 1 | 24 |
| 2 | 17 |
| 3 | 9 |

## 4. Prévision de la consommation du lendemain

| Modèle | MAE | RMSE | R² | Gain vs J-1 | MAE RP | MAE RS |
|---|---|---|---|---|---|---|
| Veille (J-1) | 2.497 | 3.767 | 0.684 | 0.000 | 2.525 | 2.086 |
| Même jour, semaine d'avant (J-7) | 3.611 | 5.242 | 0.388 | -0.446 | 3.641 | 3.172 |
| Moyenne des 7 derniers jours | 2.604 | 3.841 | 0.672 | -0.043 | 2.627 | 2.267 |
| Régression linéaire, variables de base | 2.355 | 3.429 | 0.738 | 0.057 | 2.372 | 2.107 |
| Random Forest, variables de base | 2.326 | 3.417 | 0.740 | 0.068 | 2.349 | 1.997 |
| Gradient boosting, variables enrichies | 2.296 | 3.360 | 0.749 | 0.081 | 2.319 | 1.965 |

## 5. Génération de courbes

| Groupe | Saison | Générateur | MAE profil moyen | MAE écart type | Wasserstein total | Jours vides réels | Jours vides générés | AUC discriminateur |
|---|---|---|---|---|---|---|---|---|
| RP | hiver | profil_moyen | 0.001 | 0.262 | 9.581 | 0.054 | 0.000 | 0.997 |
| RP | hiver | acp_gmm | 0.007 | 0.022 | 1.164 | 0.054 | 0.046 | 0.972 |
| RP | ete | profil_moyen | 0.003 | 0.166 | 3.436 | 0.056 | 0.000 | 0.998 |
| RP | ete | acp_gmm | 0.009 | 0.045 | 0.678 | 0.056 | 0.024 | 0.977 |
| RS | hiver | profil_moyen | 0.004 | 0.264 | 11.273 | 0.385 | 0.000 | 0.998 |
| RS | hiver | acp_gmm | 0.010 | 0.037 | 0.920 | 0.385 | 0.280 | 0.976 |
| RS | ete | profil_moyen | 0.003 | 0.163 | 4.175 | 0.163 | 0.000 | 0.997 |
| RS | ete | acp_gmm | 0.007 | 0.042 | 0.707 | 0.163 | 0.106 | 0.974 |
