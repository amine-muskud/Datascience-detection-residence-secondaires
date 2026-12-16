# Repérer les résidences secondaires avec les courbes Linky

Ce projet part d'une question simple : en regardant seulement la consommation électrique d'un logement, est-ce qu'on peut dire si quelqu'un y vit toute l'année (résidence principale, RP) ou seulement de temps en temps (résidence secondaire, RS) ?

Pour y répondre, j'ai travaillé sur un jeu de données ouvert d'Enedis qui contient les courbes de charge de 500 compteurs Linky, une mesure toutes les 30 minutes pendant un an. Le projet de départ était une série de 4 notebooks (clustering, classification, prévision, génération) avec un tableau de bord Streamlit. Je l'ai repris pour en faire un vrai projet Python, et surtout pour vérifier si les résultats tenaient debout. Plusieurs ne tenaient pas, donc j'ai construit une façon de les mesurer pour de vrai et j'ai amélioré les méthodes.

![Tableau de bord : un logement souvent vide, une ligne par jour et une colonne par demi-heure](docs/img/tableau_de_bord.png)

## Pourquoi c'est utile

Savoir si un logement est habité à l'année, ça intéresse plusieurs acteurs. Une commune, par exemple, puisque la taxe d'habitation existe encore pour les résidences secondaires. Ou le gestionnaire du réseau électrique, qui doit prévoir la consommation d'un quartier, et un village de bord de mer ne se comporte pas du tout pareil en août et en février.

Le problème, c'est que personne ne déclare ça à son fournisseur d'électricité. La seule trace, c'est la courbe de consommation. Une RS a des périodes où il n'y a personne : la consommation tombe au minimum (le frigo, la box internet, parfois le chauffe-eau) ou à zéro si le compteur est coupé. Le but est de repérer ces périodes de façon fiable.

## Les données

| | |
|---|---|
| Jeu de données | [Courbes de charge fictives expérimentales, profil RES2, plage 6 à 9 kVA](https://opendata.enedis.fr/datasets/courbes-de-charges-fictives-res2-6-9) |
| Producteur | Enedis, plateforme open data |
| Licence | Licence Ouverte / Open Licence version 2.0 (Etalab) |
| Contenu | 500 compteurs, une valeur toutes les 30 minutes, du 1er novembre 2023 au 29 octobre 2024 |
| Taille | 8,7 millions de lignes, 392 Mo en CSV (50 Mo zippé) |
| Colonnes | `ID` (identifiant du compteur), `horodate` (heure locale avec décalage UTC), `valeur` (puissance moyenne en W) |

Le profil RES2 correspond à des particuliers en option heures pleines / heures creuses, avec une puissance souscrite entre 6 et 9 kVA.

Il y a un point important à savoir : ces courbes sont fictives. Enedis les a générées avec un modèle génératif (un GAN) entraîné sur de vraies courbes, et les identifiants sont inventés aussi. Il n'y a donc personne de réel derrière, et c'est sans doute ce qui permet de les publier. Ça veut aussi dire deux choses pour ce projet :

1. aucune étiquette ne dit quel logement est une RS, il faut donc trouver un autre moyen de vérifier les résultats ;
2. certains motifs peuvent venir du GAN et pas de la vraie vie (on voit par exemple des plateaux parfaitement plats pendant plusieurs heures).

![Consommation moyenne par jour sur l'année, et journée type en hiver et en été](docs/img/conso_annee.png)

On voit bien le chauffage électrique : un logement consomme en moyenne 27 kWh par jour en janvier contre 10 en été. Les week-ends sont aussi un peu plus hauts que la semaine (16,7 contre 15,6 kWh), parce que les gens sont plus souvent chez eux.

## Le projet de départ

Les 4 notebooks d'origine faisaient ceci :

| Étape | Méthode | Résultat obtenu |
|---|---|---|
| 1. Clustering | 6 variables par logement, puis K-Means avec 2 groupes | 469 RP et 31 RS |
| 2. Classification | Régression logistique, Random Forest et réseau de neurones entraînés sur les groupes du K-Means | Précision et rappel autour de 0,99 à 1,00 |
| 3. Prévision | Régression linéaire et Random Forest pour prévoir la consommation du lendemain | R² de 0,75 |
| 4. Génération | Profil moyen de chaque groupe plus un bruit gaussien lissé | Erreur sur le profil moyen proche de 0 |

Les 6 variables du clustering étaient :

| Variable | Ce qu'elle mesure |
|---|---|
| `active_day_rate` | part des jours où la consommation est supérieure à 0 |
| `max_gap_days` | plus longue suite de jours à 0 |
| `n_periodes` | nombre de périodes d'activité séparées par des jours à 0 |
| `conso_moy_kWh` | consommation moyenne par jour |
| `r_ete` | consommation d'été divisée par la consommation moyenne |
| `delta_hiver_ete` | consommation d'hiver moins consommation d'été |

## Ce qui n'allait pas

En reprenant les notebooks, je me suis rendu compte que les bons chiffres ne prouvaient pas grand chose.

### 1. La classification se notait elle-même

Les modèles de classification étaient entraînés pour retrouver les groupes du K-Means, avec les mêmes variables que celles qui avaient servi à faire ces groupes. Ils apprennent donc juste à recopier le K-Means. J'ai vérifié : un arbre de décision qui pose une seule question ("est-ce que `active_day_rate` est inférieur à 0,93 ?") obtient déjà un F1 de 0,94. Le score de 0,99 mesure si le modèle imite le K-Means, pas s'il trouve les résidences secondaires.

### 2. Le nombre de RS dépendait de la méthode

Sans étiquettes, rien ne dit que 31 est le bon nombre. J'ai relancé le même découpage avec d'autres méthodes et en tirant les logements au hasard (bootstrap) :

| Test | Résultat |
|---|---|
| K-Means (en heure française) | 32 RS |
| Classification hiérarchique (Ward) | 37 RS |
| Mélange gaussien | 84 RS |
| K-Means sur 200 tirages | entre 19 et 37 RS pour la grande majorité des tirages, mais 6 % des tirages coupent complètement ailleurs, avec plus de 90 logements dans le groupe RS |
| Logements classés RS dans au moins 95 % des tirages | 18 sur 32 |

![Nombre de RS selon la méthode, et distribution sur 200 tirages](docs/img/methodes_reel.png)

Le score de silhouette pour 2 groupes est élevé (0,67), mais il dit seulement qu'il existe un petit groupe bien à part des autres, pas que ce groupe est celui des RS.

### 3. D'autres points

La prévision n'était comparée à aucune méthode naïve. Or prévoir "demain comme aujourd'hui" marche déjà très bien sur ce genre de données, donc un R² de 0,75 seul ne dit pas si le modèle apporte quelque chose.

La génération était évaluée seulement sur le profil moyen. Un générateur qui recopie la moyenne et ajoute un peu de bruit a forcément un score parfait sur ce critère, même si ses journées ne ressemblent à rien.

Enfin, les heures étaient lues en UTC au lieu de l'heure française, et le chemin du fichier était écrit à la manière Windows, ce qui cassait le code sur un autre ordinateur.

## Ce que j'ai fait

### Étape 1 : passer des notebooks à un projet Python

J'ai réécrit le code en un package `rsrp` avec un module par sujet, une ligne de commande qui refait toute l'analyse, des tests et une intégration continue sur GitHub. Le jeu de données se télécharge directement depuis le site d'Enedis avec une vérification de l'empreinte du fichier. Les heures sont maintenant lues en heure française.

### Étape 2 : fabriquer une vérité terrain

C'était le cœur du problème : pour mesurer si une méthode trouve les RS, il faut savoir lesquelles sont des RS. Comme le jeu Enedis n'a pas d'étiquettes, j'ai construit un banc d'essai en cachant des résidences secondaires dans les vraies courbes.

1. Je pars des 416 logements qui n'ont aucun jour à zéro sur l'année.
2. J'en transforme 8 % (33 logements) en RS. C'est un peu moins que la moyenne française, autour de 10 % selon l'Insee. Chaque RS reçoit un calendrier de présence : week-ends et vacances, été seulement, location saisonnière, ou presque toute l'année.
3. Les jours où le logement est vide, je remplace la vraie courbe par une consommation de logement vide, calculée à partir du talon du logement lui-même (sa consommation minimale), avec un peu de chauffage hors gel en hiver et quelques pics aléatoires. Dans 15 % des cas, le compteur est coupé et la consommation tombe à zéro.
4. Pour piéger les méthodes, je transforme aussi 7 % de logements en RP avec une longue absence (un long voyage, un séjour à l'hôpital, un emménagement en cours d'année). Ce sont toujours des RP, il ne faut pas les classer en RS.
5. Je refais tout ça avec 5 tirages différents et je donne la moyenne et l'écart type.

Les jours où le logement est occupé restent les vraies courbes Enedis, on ne travaille donc pas sur des données entièrement inventées.

![Une vraie courbe, la même transformée en RS, et une RS probable trouvée dans les données](docs/img/exemple_courbes.png)

Sur ces cartes, chaque ligne est un jour et chaque colonne une demi-heure. Au milieu, on voit le même logement transformé en RS : il ne reste que les week-ends, les vacances et l'été, le reste de l'année il consomme presque rien. À droite, c'est un logement du jeu Enedis que toutes les méthodes classent en RS : il est vide une bonne partie de l'hiver et du printemps, avec le compteur coupé.

### Étape 3 : des variables qui décrivent l'occupation

Les variables d'origine comptent les jours à exactement zéro. Le souci, c'est qu'une RS dont le compteur reste allumé n'a presque jamais de jour à zéro : le frigo et la box tournent toujours. J'ai donc défini un jour vide comme un jour où la consommation moyenne reste sous deux fois le talon du logement (le talon étant le 5e centile de ses demi-heures non nulles), ou à zéro. À partir de là :

| Variable | Ce qu'elle mesure |
|---|---|
| `part_jours_vides` | part des jours vides sur l'année |
| `plus_longue_absence` | plus longue suite de jours vides |
| `nb_sejours` | nombre de séjours (périodes occupées séparées par des jours vides) |
| `ecart_weekend` | le logement est-il plus souvent occupé le week-end ? |
| `ecart_vacances` | plus souvent occupé pendant les vacances scolaires ? |
| `ecart_ete_hiver` | plus souvent occupé l'été que l'hiver ? |

J'y ajoute la consommation moyenne et l'écart hiver/été du projet de départ.

### Étape 4 : comparer les méthodes sur le banc d'essai

J'ai comparé les méthodes sans étiquettes (comme dans le projet de départ) et les méthodes avec étiquettes, évaluées en validation croisée pour qu'un logement ne soit jamais noté par un modèle qui l'a vu pendant l'entraînement.

| Méthode | Précision | Rappel | F1 |
|---|---|---|---|
| K-Means, variables d'origine (projet de départ) | 0,69 ± 0,29 | 0,19 ± 0,03 | 0,30 ± 0,06 |
| Mélange gaussien, variables d'origine | 0,49 ± 0,17 | 0,22 ± 0,06 | 0,31 ± 0,09 |
| Règle "plus de 7 % de jours à zéro" | 0,46 ± 0,16 | 0,19 ± 0,03 | 0,27 ± 0,06 |
| K-Means, variables d'occupation | 0,91 ± 0,10 | 0,57 ± 0,10 | 0,70 ± 0,10 |
| Random Forest, variables d'origine | 0,77 ± 0,04 | 0,88 ± 0,04 | 0,82 ± 0,01 |
| Random Forest, variables d'occupation | 0,85 ± 0,07 | 0,89 ± 0,07 | 0,87 ± 0,05 |
| Réseau de neurones, variables d'occupation | 0,90 ± 0,07 | 0,84 ± 0,08 | 0,86 ± 0,08 |

La précision, c'est la part des logements classés RS qui en sont vraiment. Le rappel, c'est la part des vraies RS qu'on a retrouvées. Le F1 combine les deux. Le tableau complet, avec l'aire sous la courbe précision rappel, est dans [reports/resultats.md](reports/resultats.md).

![F1 de chaque méthode sur les 5 bancs d'essai](docs/img/banc_f1.png)

Le détail par type de logement montre pourquoi le K-Means de départ plafonne :

![Part de logements classés RS selon leur profil](docs/img/detail_profils.png)

Il ne trouve que les RS dont le compteur est coupé, et il classe aussi en RS 14 % des RP avec une longue absence, celles qui ont coupé le compteur en partant. Toutes les RS qui gardent le compteur allumé lui échappent. Avec les variables d'occupation, le K-Means en retrouve à peu près la moitié, et le Random Forest presque toutes. Les RS presque principales (occupées environ les trois quarts de l'année) restent invisibles pour tout le monde, ce qui est logique : à ce stade, elles ressemblent vraiment à des RP.

### Étape 5 : combien d'étiquettes faut-il ?

Les méthodes avec étiquettes sont meilleures, mais dans la vraie vie il faut payer quelqu'un pour vérifier les logements un par un. J'ai donc regardé combien de logements étiquetés il faut pour entraîner le Random Forest.

![F1 selon le nombre de logements étiquetés](docs/img/apprentissage.png)

Avec 40 logements étiquetés (dont seulement 3 RS), on arrive déjà au niveau du K-Means sur les variables d'occupation. Vers 80 logements, la courbe se stabilise autour de 0,80. Une petite campagne de vérification suffirait donc à gagner beaucoup.

### Étape 6 : retour sur les vraies courbes

Sur les 500 logements du jeu Enedis, j'ai appliqué trois méthodes : le K-Means de départ (32 RS), le K-Means sur les variables d'occupation (40 RS), et un Random Forest entraîné sur les bancs d'essai (13 RS). Pour ce dernier, chaque logement est noté par un modèle qui ne l'a jamais vu, ni tel quel ni transformé en RS.

| Nombre de méthodes qui disent RS | Logements |
|---|---|
| 3 | 9 |
| 2 | 17 |
| 1 | 24 |
| 0 | 450 |

Les 26 logements qui ont au moins deux votes sont dans [reports/rs_probables.csv](reports/rs_probables.csv). Je ne peux pas dire combien sont vraiment des RS, puisque les données sont fictives et sans étiquettes, mais ce sont ceux sur lesquels je parierais en premier.

### Étape 7 : la prévision, avec des points de comparaison

J'ai gardé la prévision du projet de départ (consommation totale du lendemain pour chaque logement) et je l'ai comparée à trois méthodes naïves. Le découpage est chronologique : on apprend sur le début de l'année et on teste sur les 20 % de jours restants (du 19 août au 29 octobre 2024), pour ne jamais utiliser le futur.

| Modèle | Erreur absolue moyenne (kWh/jour) | R² | Gain par rapport à la veille |
|---|---|---|---|
| Même jour la semaine d'avant | 3,61 | 0,39 | moins 45 % |
| Moyenne des 7 derniers jours | 2,60 | 0,67 | moins 4 % |
| Consommation de la veille | 2,50 | 0,68 | référence |
| Régression linéaire (projet de départ) | 2,36 | 0,74 | 5,7 % |
| Random Forest (projet de départ) | 2,33 | 0,74 | 6,8 % |
| Gradient boosting avec variables en plus | 2,30 | 0,75 | 8,1 % |

![Erreur de chaque méthode de prévision](docs/img/prevision.png)

Les modèles du projet de départ battent bien la veille, mais de peu. Le gradient boosting, avec des moyennes glissantes, les jours fériés, les vacances scolaires et l'étiquette RS en plus, gagne encore un peu.

### Étape 8 : mieux générer, et surtout mieux évaluer

Pour la génération, j'ai d'abord ajouté de vraies mesures de qualité :

| Mesure | Question posée |
|---|---|
| Erreur sur l'écart type par demi-heure | Les journées générées varient-elles autant que les vraies ? |
| Distance de Wasserstein sur le total du jour | La répartition des totaux journaliers est-elle la même ? |
| Part de jours vides | Le générateur produit-il des jours où il n'y a personne ? |
| AUC d'un discriminateur | Un Random Forest arrive-t-il à distinguer les vraies journées des fausses ? 0,5 veut dire indiscernable, 1 veut dire facile. |

Puis j'ai écrit un nouveau générateur : je passe les journées en logarithme, je les résume avec une ACP à 10 composantes, je modélise ces composantes avec un mélange gaussien, et j'ajoute à chaque journée générée le résidu d'une vraie journée tirée au hasard pour garder les petits pics.

| Groupe | Générateur | Erreur écart type | Wasserstein | Jours vides (vrai / généré) | AUC discriminateur |
|---|---|---|---|---|---|
| RP hiver | départ | 0,262 | 9,58 | 5,4 % / 0 % | 0,997 |
| RP hiver | nouveau | 0,022 | 1,16 | 5,4 % / 4,6 % | 0,972 |
| RS hiver | départ | 0,264 | 11,27 | 38,5 % / 0 % | 0,998 |
| RS hiver | nouveau | 0,037 | 0,92 | 38,5 % / 28,0 % | 0,976 |

![Journées générées pour les RS en hiver](docs/img/generation_rs_hiver.png)

Le générateur de départ ne produit jamais de jour vide, alors que plus d'un jour d'hiver sur trois est vide chez les RS. Le nouveau est beaucoup plus proche, mais le discriminateur arrive encore à faire la différence (AUC de 0,97). C'est mieux, mais on reste loin de journées impossibles à distinguer des vraies.

### Étape 9 : le tableau de bord

Le tableau de bord Streamlit a été réécrit autour du package. Il lit le jeu Enedis, un CSV importé, ou des courbes simulées. Il a quatre onglets : une vue d'ensemble, la fiche d'un logement (carte jour par demi-heure et jours vides), la détection avec les deux K-Means, et les résultats complets du projet.

## Ce que j'en retiens

1. Sans étiquettes, le nombre de résidences secondaires trouvé dépend surtout de la méthode choisie. Le 31 du projet de départ n'était qu'une réponse possible parmi d'autres.
2. Le K-Means de départ trouve uniquement les logements dont le compteur est coupé (F1 de 0,30 sur le banc d'essai). Il confond aussi ces RS avec des RP qui ont coupé le courant pendant une longue absence.
3. En décrivant mieux l'occupation (jours sous le talon au lieu de jours à zéro), le même K-Means passe à un F1 de 0,70 avec une précision de 0,91.
4. Avec 80 logements étiquetés, un Random Forest atteint environ 0,80, et 0,87 quand il apprend sur tout le banc. Avec des étiquettes, même les variables d'origine marchent bien (0,82). Ce qui manquait surtout, c'était des étiquettes, plus que des variables.
5. En prévision, les modèles battent la méthode naïve de 6 à 8 % seulement. La consommation de la veille est déjà une très bonne prévision.
6. Une mesure qui ne peut pas échouer, comme l'erreur sur le profil moyen, ne dit rien sur la qualité. Il faut la comparer à une référence naïve, ou utiliser un test qui peut répondre non.

## Limites

Le banc d'essai repose sur mes propres hypothèses sur ce que consomme un logement vide. Comme les variables d'occupation partent de la même idée de talon, le banc les avantage forcément un peu. Les scores sont donc à lire comme une comparaison entre méthodes, pas comme la performance qu'on aurait sur de vraies résidences secondaires.

Les données sont générées par un GAN et ne couvrent qu'une année et un seul profil de clients. Il n'y a pas de météo, alors qu'elle explique une bonne partie de la consommation l'hiver. Les RS presque principales ne sont trouvées par aucune méthode.

## Organisation du code

```
rsrp/
  telechargement.py   téléchargement du jeu Enedis et vérification de l'empreinte
  donnees.py          lecture du CSV, passage en tableau logements × jours × demi-heures
  calendrier.py       jours fériés, vacances scolaires par zone, saisons
  variables.py        variables d'origine, talon, jours vides, variables d'occupation
  detection.py        K-Means, mélange gaussien, Ward, règles, modèles supervisés, scores
  injection.py        banc d'essai : RS cachées dans les vraies courbes
  simulation.py       courbes entièrement simulées (tests et démo hors ligne)
  prevision.py        jeu de prévision, découpage chronologique, références naïves
  generation.py       générateur de départ, nouveau générateur, mesures de qualité
  evaluation.py       enchaînement de toutes les évaluations
  rapport.py          tableaux Markdown, JSON et liste des RS probables
  figures.py          figures du README
  __main__.py         ligne de commande
app.py                tableau de bord Streamlit
tests/                tests pytest (28 tests, sans besoin de télécharger les données)
reports/              résultats de la dernière analyse sur le jeu Enedis
docs/img/             figures
```

## Lancer le projet

Il faut Python 3.11 ou plus récent.

1. Installer les dépendances :

```bash
pip install -r requirements.txt
```

2. Télécharger le jeu Enedis (50 Mo, décompressé dans `data/`) :

```bash
python -m rsrp telecharger
```

3. Lancer toute l'analyse. Elle prend environ 3 minutes et réécrit `reports/` et `docs/img/` :

```bash
python -m rsrp analyser
```

4. Ouvrir le tableau de bord :

```bash
streamlit run app.py
```

Sans télécharger les données, on peut tout faire tourner sur des courbes simulées :

```bash
python -m rsrp analyser --simulation --rapide
```

Et pour les tests :

```bash
pytest -q
```

## Technologies

| Domaine | Outils |
|---|---|
| Langage | Python |
| Données | pandas, NumPy |
| Apprentissage automatique | scikit-learn |
| Statistiques | SciPy |
| Graphiques | Matplotlib, Plotly |
| Tableau de bord | Streamlit |
| Qualité | pytest, Ruff, GitHub Actions |

## Source des données

Enedis, [Courbes de charge fictives expérimentales] Profil RES2, Plage ]6-9 kVA], open data Enedis, Licence Ouverte / Open Licence version 2.0. Les données ne sont pas incluses dans ce dépôt, la commande `python -m rsrp telecharger` les récupère sur le site d'Enedis.
