from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from rsrp import calendrier
from rsrp.donnees import Courbes

N_RETARDS = 7
RETARDS = [f"lag_{k}" for k in range(1, N_RETARDS + 1)]
VARIABLES_ORIGINE = RETARDS + ["jour_semaine", "mois", "est_weekend"]
VARIABLES_ENRICHIES = VARIABLES_ORIGINE + [
    "moyenne_7",
    "moyenne_28",
    "ecart_type_7",
    "ferie",
    "vacances",
    "residence_secondaire",
]


def jeu_prevision(courbes: Courbes, residence_secondaire=None) -> pd.DataFrame:
    journalier = courbes.journalier()
    n, d = journalier.shape
    if residence_secondaire is None:
        residence_secondaire = np.zeros(n, dtype=int)
    jours = courbes.jours
    ferie = calendrier.feries(jours)
    vac = calendrier.vacances(jours)
    blocs = []
    for i in range(n):
        serie = pd.Series(journalier[i], index=jours)
        decalee = serie.shift(1)
        bloc = pd.DataFrame(
            {
                "id": courbes.ids[i],
                "date": jours,
                "cible": serie.to_numpy(),
                "moyenne_7": decalee.rolling(7, min_periods=1).mean().to_numpy(),
                "moyenne_28": decalee.rolling(28, min_periods=1).mean().to_numpy(),
                "ecart_type_7": decalee.rolling(7, min_periods=2).std().to_numpy(),
                "jour_semaine": jours.day_of_week,
                "mois": jours.month,
                "est_weekend": (jours.day_of_week >= 5).astype(int),
                "ferie": ferie.astype(int),
                "vacances": vac.astype(int),
                "residence_secondaire": int(residence_secondaire[i]),
            }
        )
        for k in range(1, N_RETARDS + 1):
            bloc[f"lag_{k}"] = serie.shift(k).to_numpy()
        blocs.append(bloc.iloc[N_RETARDS:])
    jeu = pd.concat(blocs, ignore_index=True)
    return jeu.dropna(subset=["cible"] + RETARDS).fillna({"ecart_type_7": 0.0})


def decoupage_chronologique(jeu: pd.DataFrame, part_test: float = 0.2):
    dates = np.sort(jeu["date"].unique())
    coupure = dates[int(len(dates) * (1 - part_test))]
    return jeu[jeu["date"] < coupure], jeu[jeu["date"] >= coupure]


def _metriques(y, pred) -> dict:
    return {
        "mae": mean_absolute_error(y, pred),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": r2_score(y, pred),
    }


def evaluer(jeu: pd.DataFrame, graine: int = 42) -> tuple[pd.DataFrame, dict]:
    train, test = decoupage_chronologique(jeu)
    y = test["cible"].to_numpy()
    predictions = {
        "Veille (J-1)": test["lag_1"].to_numpy(),
        "Même jour, semaine d'avant (J-7)": test["lag_7"].to_numpy(),
        "Moyenne des 7 derniers jours": test["moyenne_7"].to_numpy(),
    }
    modeles = {
        "Régression linéaire (projet initial)": (LinearRegression(), VARIABLES_ORIGINE),
        "Random Forest (projet initial)": (
            RandomForestRegressor(
                n_estimators=100, min_samples_leaf=5, random_state=graine, n_jobs=-1
            ),
            VARIABLES_ORIGINE,
        ),
        "Gradient boosting (variables enrichies)": (
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=graine),
            VARIABLES_ENRICHIES,
        ),
    }
    for nom, (modele, colonnes) in modeles.items():
        modele.fit(train[colonnes], train["cible"])
        predictions[nom] = np.maximum(modele.predict(test[colonnes]), 0)
    reference = mean_absolute_error(y, predictions["Veille (J-1)"])
    rs = test["residence_secondaire"].to_numpy() == 1
    lignes = []
    for nom, pred in predictions.items():
        ligne = {"modele": nom, **_metriques(y, pred)}
        ligne["gain_vs_veille"] = 1 - ligne["mae"] / reference
        ligne["mae_rp"] = mean_absolute_error(y[~rs], pred[~rs]) if (~rs).any() else np.nan
        ligne["mae_rs"] = mean_absolute_error(y[rs], pred[rs]) if rs.any() else np.nan
        lignes.append(ligne)
    return pd.DataFrame(lignes), {"test": test, "predictions": predictions}
