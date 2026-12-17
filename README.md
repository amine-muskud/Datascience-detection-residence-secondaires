# Détection de résidences secondaires à partir de courbes de charge Linky

<p>
<img alt="Machine Learning" src="https://img.shields.io/badge/Machine%20Learning-6A4CE2?style=flat-square">
<img alt="Clustering" src="https://img.shields.io/badge/Clustering-00B894?style=flat-square">
<img alt="Classification" src="https://img.shields.io/badge/Classification-257DE0?style=flat-square">
<img alt="Feature engineering" src="https://img.shields.io/badge/Feature%20engineering-EC4647?style=flat-square">
<img alt="Évaluation de modèles" src="https://img.shields.io/badge/%C3%89valuation%20de%20mod%C3%A8les-008A17?style=flat-square">
<img alt="Séries temporelles" src="https://img.shields.io/badge/S%C3%A9ries%20temporelles-D28E05?style=flat-square">
<img alt="Modèles génératifs" src="https://img.shields.io/badge/Mod%C3%A8les%20g%C3%A9n%C3%A9ratifs-E24D8B?style=flat-square">
<img alt="Data visualisation" src="https://img.shields.io/badge/Data%20visualisation-F47230?style=flat-square">
<img alt="Open data Enedis" src="https://img.shields.io/badge/Open%20data%20Enedis-1F5FAD?style=flat-square">
</p>
<p>
<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
<img alt="pandas" src="https://img.shields.io/badge/pandas-150458?style=flat-square&amp;logo=pandas&amp;logoColor=white">
<img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white">
<img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&amp;logo=scikitlearn&amp;logoColor=white">
<img alt="SciPy" src="https://img.shields.io/badge/SciPy-0054A6?style=flat-square&amp;logo=scipy&amp;logoColor=white">
<img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square">
<img alt="Plotly" src="https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&amp;logo=plotly&amp;logoColor=white">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&amp;logo=streamlit&amp;logoColor=white">
<img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&amp;logo=pytest&amp;logoColor=white">
<img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat-square&amp;logo=githubactions&amp;logoColor=white">
</p>

Projet de data science réalisé dans le cadre d'un projet scolaire. Objectif : classer des logements en résidence principale (RP) ou résidence secondaire (RS) à partir de leur seule courbe de charge électrique, sur 500 compteurs Linky de l'open data Enedis au pas de 30 minutes.

Le projet couvre toute la chaîne : ingestion des données, feature engineering, clustering et classification supervisée, banc d'essai semi-synthétique avec vérité terrain pour évaluer les méthodes, prévision de la consommation à J+1, génération de courbes synthétiques, et un package Python avec ligne de commande, rapport automatique, tableau de bord Streamlit, tests et intégration continue.

![Tableau de bord Streamlit : carte jour × demi-heure d'un logement souvent vide](docs/img/tableau_de_bord.png)

## Données

| | |
|---|---|
| Source | [Courbes de charge fictives expérimentales, profil RES2, plage 6 à 9 kVA](https://opendata.enedis.fr/datasets/courbes-de-charges-fictives-res2-6-9), open data Enedis |
| Licence | Licence Ouverte / Open Licence version 2.0 (Etalab) |
| Volume | 500 compteurs × 17 472 demi-heures = 8,7 millions de lignes (392 Mo en CSV, 50 Mo zippé) |
| Période | 1er novembre 2023 au 29 octobre 2024 |
| Schéma | `ID;horodate;valeur`, horodate ISO avec décalage UTC, valeur en W (puissance moyenne sur la demi-heure) |
| Représentation | tenseur NumPy `(500, 364, 48)` en kWh par demi-heure, en heure locale Europe/Paris, NaN pour les mesures absentes |

Les courbes sont générées par Enedis avec un GAN entraîné sur de vraies courbes, et les identifiants sont fictifs. Il n'y a donc aucune étiquette RP/RS, ce qui oblige à construire une vérité terrain pour l'évaluation (section 4). Le dataset n'est pas versionné : `python -m rsrp telecharger` le récupère sur l'API data-fair d'Enedis et vérifie son empreinte MD5.

![Consommation moyenne journalière et profil intra journalier hiver/été](docs/img/conso_annee.png)

## 1. Ingestion et représentation

`rsrp/donnees.py` détecte le séparateur, normalise les noms de colonnes, convertit les horodates en heure locale puis remplit un tableau `(clients, jours, demi-heures)` par indexation vectorisée (environ 4 s pour les 8,7 millions de lignes). Travailler en heure locale garde les journées alignées sur le rythme réel du logement, y compris aux changements d'heure. `rsrp/calendrier.py` fournit les jours fériés et les vacances scolaires 2023-2024 par zone A, B et C.

## 2. Feature engineering

Deux jeux de variables par logement (`rsrp/variables.py`).

Variables d'activité, calculées à partir des jours à consommation nulle :

| Variable | Définition |
|---|---|
| `active_day_rate` | part de jours avec une consommation strictement positive |
| `max_gap_days` | plus longue suite de jours à zéro |
| `n_periodes` | nombre de séquences de jours actifs |
| `conso_moy_kWh` | consommation journalière moyenne |
| `r_ete` | rapport entre la consommation d'été et la moyenne annuelle |
| `delta_hiver_ete` | consommation journalière moyenne en hiver moins en été |

Variables d'occupation. Une RS dont le compteur reste sous tension (réfrigérateur, box, chauffage hors gel) n'a presque jamais de jour à zéro, donc les variables d'activité ne la voient pas. Je définis le talon d'un logement comme le 5e centile de ses demi-heures non nulles, et un jour vide comme un jour dont la moyenne est nulle ou inférieure à 2 × talon. Le seuil est relatif à chaque logement, ce qui le rend indépendant du niveau de consommation.

| Variable | Définition |
|---|---|
| `part_jours_vides` | proportion de jours vides |
| `plus_longue_absence` | plus longue série de jours vides |
| `nb_sejours` | nombre de séquences occupées |
| `ecart_weekend` | taux d'occupation week-end moins semaine |
| `ecart_vacances` | taux d'occupation vacances scolaires moins hors vacances |
| `ecart_ete_hiver` | taux d'occupation été moins hiver |

S'y ajoutent `conso_moy_kWh` et `delta_hiver_ete`.

## 3. Clustering sur les vraies courbes

K-Means (k = 2) sur les variables d'activité standardisées, comparé à une classification hiérarchique de Ward et à un mélange gaussien, puis robustesse du découpage par bootstrap :

| Analyse | Résultat |
|---|---|
| K-Means | 32 RS |
| Classification hiérarchique (Ward) | 37 RS |
| Mélange gaussien (GMM, covariance pleine) | 84 RS |
| Accord K-Means / GMM (ARI) | 0,44 |
| Bootstrap K-Means, 200 tirages | 19 à 37 RS pour la majorité des tirages, 6 % des tirages produisent une partition différente (plus de 90 logements dans le groupe RS) |
| Noyau stable (RS dans au moins 95 % des tirages) | 18 logements |
| Silhouette | 0,67 pour k = 2, puis 0,35 ou moins |

![Nombre de RS selon la méthode et distribution bootstrap](docs/img/methodes_reel.png)

La silhouette élevée à k = 2 traduit surtout la présence d'un petit groupe isolé. Sans étiquettes, le nombre de RS dépend fortement de la méthode, d'où le banc d'essai.

## 4. Banc d'essai semi-synthétique

Pour obtenir une vérité terrain, `rsrp/injection.py` cache des résidences secondaires dans les vraies courbes :

1. Réserve : les 416 logements sans aucun jour à zéro.
2. 8 % (33 logements) deviennent des RS, avec un calendrier d'occupation tiré parmi 4 profils : week-ends et vacances (50 %), été (25 %), location saisonnière (15 %), quasi principale (10 %). Les vacances suivent la zone scolaire tirée au hasard.
3. Les jours d'absence sont remplacés par un modèle de logement vide construit sur le client lui-même : profil de talon (10e centile des demi-heures positives, par créneau) × U(0,7 ; 1,3) × bruit lognormal (σ = 0,2), plus une part U(0,1 ; 0,35) du surplus de chauffage hiver/été pondérée par mois (hors gel), plus des pics de Poisson(0,3). 15 % des RS ont le compteur coupé (zéros).
4. Jours d'arrivée et de départ partiels : arrivée à 18 h, départ à 16 h.
5. 7 % de RP difficiles (longue absence, emménagement en cours d'année) en mode coupure, veille ou éco, pour mesurer les faux positifs.
6. 5 graines, résultats en moyenne ± écart type.

Les jours occupés restent les vraies courbes Enedis.

![Courbe réelle, même logement transformé en RS, RS probable du jeu Enedis](docs/img/exemple_courbes.png)

## 5. Comparaison des méthodes de détection

Protocole : méthodes non supervisées appliquées telles quelles ; méthodes supervisées en validation croisée stratifiée à 5 plis (`predict_proba`, seuil 0,5), entraînées sur la vérité du banc. Modèles : régression logistique (`class_weight="balanced"`), Random Forest (300 arbres, `balanced`), MLP (64, 32). Métriques sur la classe RS : précision, rappel, F1, PR-AUC.

| Méthode | Précision | Rappel | F1 | PR-AUC |
|---|---|---|---|---|
| K-Means, variables d'activité | 0,69 ± 0,29 | 0,19 ± 0,03 | 0,30 ± 0,06 | |
| GMM, variables d'activité | 0,49 ± 0,17 | 0,22 ± 0,06 | 0,31 ± 0,09 | |
| Règle `active_day_rate` ≤ 0,93 | 0,46 ± 0,16 | 0,19 ± 0,03 | 0,27 ± 0,06 | 0,25 |
| K-Means, variables d'occupation | 0,91 ± 0,10 | 0,57 ± 0,10 | 0,70 ± 0,10 | |
| Random Forest, variables d'activité | 0,77 ± 0,04 | 0,88 ± 0,04 | 0,82 ± 0,01 | 0,89 |
| MLP, variables d'activité | 0,84 ± 0,06 | 0,82 ± 0,06 | 0,83 ± 0,05 | 0,91 |
| Random Forest, variables d'occupation | 0,85 ± 0,07 | 0,89 ± 0,07 | 0,87 ± 0,05 | 0,94 |
| MLP, variables d'occupation | 0,90 ± 0,07 | 0,84 ± 0,08 | 0,86 ± 0,08 | 0,91 |

Tableau complet dans [reports/resultats.md](reports/resultats.md).

![F1 par méthode sur 5 bancs](docs/img/banc_f1.png)

![Taux de détection par profil de logement](docs/img/detail_profils.png)

Le K-Means sur variables d'activité ne détecte que les RS au compteur coupé (100 %) et classe en RS 14 % des RP avec longue absence. Sur les variables d'occupation, le K-Means retrouve environ la moitié des RS en veille avec 6 % de faux positifs sur les RP difficiles ; le Random Forest en retrouve 96 à 100 %. Les RS quasi principales (environ 75 % d'occupation) restent indétectables.

## 6. Courbe d'apprentissage

Random Forest sur variables d'occupation, entraîné sur des sous-échantillons stratifiés de 20 à 320 logements (20 répétitions), évalué sur le reste du banc.

![F1 selon le nombre de logements étiquetés](docs/img/apprentissage.png)

Avec 40 étiquettes (3 RS), on atteint le niveau du K-Means sur variables d'occupation ; le F1 plafonne vers 0,80 à partir de 80 étiquettes.

## 7. Scoring des vraies courbes

Le Random Forest est entraîné sur les 5 bancs concaténés (environ 2 000 lignes) en cross-fitting : la réserve est découpée en 5 plis, et chaque logement est noté par un modèle qui ne l'a jamais vu, ni tel quel ni transformé en RS. Les logements hors réserve reçoivent la moyenne des 5 modèles. Trois méthodes votent ensuite :

| Votes RS (sur 3) | Logements |
|---|---|
| 3 | 9 |
| 2 | 17 |
| 1 | 24 |
| 0 | 450 |

K-Means activité : 32 RS ; K-Means occupation : 40 ; modèle supervisé : 13. Les 26 logements avec au moins deux votes sont exportés dans [reports/rs_probables.csv](reports/rs_probables.csv).

## 8. Prévision de la consommation à J+1

Jeu de prévision par logement et par jour. Variables de base : lags J-1 à J-7, jour de semaine, mois, week-end. Variables enrichies : variables de base, moyennes glissantes 7 et 28 jours, écart type 7 jours, jours fériés, vacances scolaires, indicateur RS. Découpage chronologique 80 / 20 (test du 19 août au 29 octobre 2024) pour éviter toute fuite temporelle.

| Modèle | MAE (kWh/j) | RMSE | R² | Gain vs J-1 |
|---|---|---|---|---|
| Naïf J-7 | 3,61 | 5,24 | 0,39 | moins 45 % |
| Naïf moyenne 7 jours | 2,60 | 3,84 | 0,67 | moins 4 % |
| Naïf J-1 | 2,50 | 3,77 | 0,68 | référence |
| Régression linéaire, variables de base | 2,36 | 3,43 | 0,74 | 5,7 % |
| Random Forest, variables de base | 2,33 | 3,42 | 0,74 | 6,8 % |
| HistGradientBoosting, variables enrichies | 2,30 | 3,36 | 0,75 | 8,1 % |

![MAE des modèles de prévision](docs/img/prevision.png)

## 9. Génération de courbes journalières

Deux générateurs (`rsrp/generation.py`). Baseline : profil moyen du groupe et de la saison, plus un bruit gaussien de même écart type par demi-heure, lissé par moyenne mobile sur 5 pas. Générateur principal : transformation `log1p`, ACP à 10 composantes, mélange gaussien à covariance pleine dont le nombre de composantes est choisi par BIC (jusqu'à 6), échantillonnage, puis ajout d'un résidu d'ACP tiré dans les vraies journées pour garder les pics haute fréquence.

Métriques : erreur sur le profil moyen, erreur sur l'écart type par demi-heure, distance de Wasserstein sur les totaux journaliers, part de jours vides, et AUC d'un discriminateur Random Forest (5 plis) entraîné à séparer vraies et fausses journées (0,5 = indiscernable).

| Groupe | Générateur | Erreur écart type | Wasserstein | Jours vides réel / généré | AUC discriminateur |
|---|---|---|---|---|---|
| RP hiver | profil moyen + bruit | 0,262 | 9,58 | 5,4 % / 0 % | 0,997 |
| RP hiver | ACP + GMM | 0,022 | 1,16 | 5,4 % / 4,6 % | 0,972 |
| RS hiver | profil moyen + bruit | 0,264 | 11,27 | 38,5 % / 0 % | 0,998 |
| RS hiver | ACP + GMM | 0,037 | 0,92 | 38,5 % / 28,0 % | 0,976 |

![Journées générées pour les RS en hiver](docs/img/generation_rs_hiver.png)

La baseline a une erreur quasi nulle sur le profil moyen mais ne produit aucun jour vide. ACP + GMM reproduit beaucoup mieux la dispersion et les absences, sans être indiscernable (AUC 0,97).

## 10. Industrialisation

| Élément | Détail |
|---|---|
| Package | `rsrp`, un module par étape, sans dépendance aux notebooks |
| Ligne de commande | `python -m rsrp telecharger`, `analyser` (pipeline complet, environ 3 min), `simuler` |
| Rapport | `reports/resultats.md`, `resultats.json`, `rs_probables.csv` et 10 figures Matplotlib régénérés à chaque analyse |
| Simulateur | courbes entièrement synthétiques avec vérité connue, pour les tests et une démo hors ligne |
| Tableau de bord | Streamlit avec cache, source au choix (jeu Enedis, CSV importé, simulation), carte jour × demi-heure par logement, comparaison des détections |
| Tests | 28 tests pytest : unitaires, pipeline de bout en bout sur simulation, application Streamlit via `AppTest` |
| CI | GitHub Actions : Ruff (lint et format) puis pytest, sans téléchargement du dataset |

## Résultats clés

| Question | Résultat |
|---|---|
| Nombre de RS sans étiquette | de 32 à 84 selon la méthode, noyau stable de 18 |
| F1 du K-Means, variables d'activité | 0,30 |
| F1 du K-Means, variables d'occupation | 0,70 (précision 0,91) |
| Meilleur F1 supervisé | 0,87 (Random Forest, PR-AUC 0,94) |
| Étiquettes nécessaires | environ 80 logements pour un F1 de 0,80 |
| Gain de prévision vs J-1 | 8,1 % avec HistGradientBoosting |
| Génération ACP + GMM vs baseline | Wasserstein divisé par 8 à 12, AUC discriminateur 0,97 |

## Limites

Le banc d'essai repose sur un modèle de logement vide que j'ai défini, et les variables d'occupation partent de la même notion de talon : le banc les avantage. Les scores servent à comparer les méthodes, pas à estimer une performance sur de vraies RS. Les données sont issues d'un GAN, sur une seule année et un seul profil tarifaire, sans météo.

## Organisation du code

```
rsrp/
  telechargement.py   téléchargement data-fair et contrôle MD5
  donnees.py          lecture CSV, tenseur clients × jours × demi-heures
  calendrier.py       jours fériés, vacances scolaires A/B/C, saisons
  variables.py        variables d'activité, talon, jours vides, variables d'occupation
  detection.py        K-Means, GMM, Ward, règles, modèles supervisés, bootstrap, métriques
  injection.py        banc d'essai semi-synthétique
  simulation.py       simulateur de courbes avec vérité terrain
  prevision.py        jeu de prévision, découpage chronologique, baselines, modèles
  generation.py       baseline profil moyen, générateur ACP + GMM, métriques de qualité
  evaluation.py       orchestration des évaluations
  rapport.py          rapport Markdown, JSON, CSV
  figures.py          figures Matplotlib
  __main__.py         ligne de commande
app.py                tableau de bord Streamlit
tests/                tests pytest
reports/              résultats de la dernière analyse
docs/img/             figures
```

## Installation et exécution

Python 3.11 ou plus récent.

```bash
pip install -r requirements.txt
```

```bash
python -m rsrp telecharger
```

```bash
python -m rsrp analyser
```

```bash
streamlit run app.py
```

Sans le dataset, sur courbes simulées :

```bash
python -m rsrp analyser --simulation --rapide
```

```bash
pytest -q
```

## Source des données

Enedis, [Courbes de charge fictives expérimentales] Profil RES2, Plage ]6-9 kVA], open data Enedis, Licence Ouverte / Open Licence version 2.0. Les données ne sont pas incluses dans le dépôt.
