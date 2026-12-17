from __future__ import annotations

import numpy as np
import pandas as pd

from rsrp import calendrier
from rsrp.donnees import Courbes

VARIABLES_ACTIVITE = [
    "active_day_rate",
    "max_gap_days",
    "n_periodes",
    "conso_moy_kWh",
    "r_ete",
    "delta_hiver_ete",
]

VARIABLES_OCCUPATION = [
    "part_jours_vides",
    "plus_longue_absence",
    "nb_sejours",
    "ecart_weekend",
    "ecart_vacances",
    "ecart_ete_hiver",
    "conso_moy_kWh",
    "delta_hiver_ete",
]

SEUIL_VIDE = 2.0
QUANTILE_TALON = 5


def plus_longue_serie(masque: np.ndarray) -> int:
    meilleur = courant = 0
    for valeur in masque:
        courant = courant + 1 if valeur else 0
        meilleur = max(meilleur, courant)
    return meilleur


def nb_debuts(actif: np.ndarray) -> int:
    if len(actif) == 0:
        return 0
    return int(actif[0]) + int(np.sum(actif[1:] & ~actif[:-1]))


def _moyenne_saison(conso: np.ndarray, saisons: np.ndarray, nom: str) -> float:
    valeurs = conso[saisons == nom]
    return float(np.mean(valeurs)) if len(valeurs) else 0.0


def variables_activite(courbes: Courbes) -> pd.DataFrame:
    journalier = courbes.journalier()
    saisons = calendrier.saison(courbes.jours)
    lignes = []
    for i, client in enumerate(courbes.ids):
        presents = ~np.isnan(journalier[i])
        conso = journalier[i][presents]
        saison_client = saisons[presents]
        actif = conso > 0
        conso_moy = float(conso.mean()) if len(conso) else 0.0
        ete = _moyenne_saison(conso, saison_client, "ete")
        hiver = _moyenne_saison(conso, saison_client, "hiver")
        lignes.append(
            {
                "id": client,
                "active_day_rate": float(actif.mean()) if len(conso) else 0.0,
                "max_gap_days": plus_longue_serie(~actif),
                "n_periodes": nb_debuts(actif),
                "conso_moy_kWh": conso_moy,
                "r_ete": ete / conso_moy if conso_moy > 0 else 0.0,
                "delta_hiver_ete": hiver - ete,
            }
        )
    return pd.DataFrame(lignes)


def talon(courbes: Courbes) -> np.ndarray:
    positifs = np.where(courbes.kwh > 0, courbes.kwh, np.nan)
    plat = positifs.reshape(courbes.n_clients, -1)
    return np.nan_to_num(np.nanpercentile(plat, QUANTILE_TALON, axis=1), nan=0.0)


def jours_vides(courbes: Courbes, seuil: float = SEUIL_VIDE) -> np.ndarray:
    presents = ~np.isnan(courbes.kwh).all(axis=2)
    moyenne = np.nanmean(np.where(presents[:, :, None], courbes.kwh, 0.0), axis=2)
    base = talon(courbes)[:, None]
    return ((moyenne <= 0) | (moyenne < seuil * base)) & presents


def _ecart(occupe: np.ndarray, masque: np.ndarray) -> float:
    if masque.all() or not masque.any():
        return 0.0
    return float(occupe[masque].mean() - occupe[~masque].mean())


def variables_occupation(courbes: Courbes, seuil: float = SEUIL_VIDE) -> pd.DataFrame:
    vides = jours_vides(courbes, seuil)
    presents = ~np.isnan(courbes.kwh).all(axis=2)
    we = calendrier.weekend(courbes.jours)
    vac = calendrier.vacances(courbes.jours)
    saisons = calendrier.saison(courbes.jours)
    activite = variables_activite(courbes).set_index("id")
    lignes = []
    for i, client in enumerate(courbes.ids):
        p = presents[i]
        vide = vides[i][p]
        occupe = (~vide).astype(float)
        ete = saisons[p] == "ete"
        hiver = saisons[p] == "hiver"
        ecart_saisons = 0.0
        if ete.any() and hiver.any():
            ecart_saisons = float(occupe[ete].mean() - occupe[hiver].mean())
        lignes.append(
            {
                "id": client,
                "part_jours_vides": float(vide.mean()) if len(vide) else 0.0,
                "plus_longue_absence": plus_longue_serie(vide),
                "nb_sejours": nb_debuts(~vide),
                "ecart_weekend": _ecart(occupe, we[p]),
                "ecart_vacances": _ecart(occupe, vac[p]),
                "ecart_ete_hiver": ecart_saisons,
                "conso_moy_kWh": activite.loc[client, "conso_moy_kWh"],
                "delta_hiver_ete": activite.loc[client, "delta_hiver_ete"],
            }
        )
    return pd.DataFrame(lignes)
