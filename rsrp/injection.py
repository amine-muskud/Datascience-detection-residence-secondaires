from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rsrp.donnees import PAS_PAR_JOUR, Courbes
from rsrp.simulation import PROFILS_RS, _occupation_par_pas, _occupation_rp, _occupation_rs
from rsrp.variables import variables_activite

PROFILS_RP_DIFFICILES = {"longue_absence": 0.6, "emmenagement": 0.4}
MOIS_CHAUFFAGE = {11: 0.6, 12: 1.0, 1: 1.0, 2: 1.0, 3: 0.6}


@dataclass
class Banc:
    courbes: Courbes
    verite: pd.DataFrame


def _profil_talon(kwh: np.ndarray) -> np.ndarray:
    positifs = np.where(kwh > 0, kwh, np.nan)
    profil = np.nanpercentile(positifs, 10, axis=0)
    return np.nan_to_num(profil, nan=float(np.nanmin(positifs)))


def _surplus_hiver(kwh: np.ndarray, mois: np.ndarray) -> np.ndarray:
    hiver = np.isin(mois, [12, 1, 2])
    ete = np.isin(mois, [6, 7, 8])
    return np.maximum(np.nanmean(kwh[hiver], axis=0) - np.nanmean(kwh[ete], axis=0), 0.0)


def _jour_absent(talon, surplus, poids_chauffage, part_chauffage, rng) -> np.ndarray:
    jour = talon * rng.uniform(0.7, 1.3) * np.exp(rng.normal(0, 0.2, PAS_PAR_JOUR))
    jour = jour + part_chauffage * poids_chauffage * surplus
    for _ in range(rng.poisson(0.3)):
        jour[int(rng.integers(0, PAS_PAR_JOUR))] += rng.uniform(0.3, 0.7)
    return jour


def transformer(
    kwh: np.ndarray, jours: pd.DatetimeIndex, occ_jour: np.ndarray, mode: str, rng
) -> np.ndarray:
    mois = jours.month.values
    talon = _profil_talon(kwh)
    surplus = _surplus_hiver(kwh, mois)
    if mode == "veille":
        part_chauffage = rng.uniform(0.1, 0.35) if rng.random() < 0.6 else 0.0
    elif mode == "eco":
        part_chauffage = rng.uniform(0.35, 0.6)
    else:
        part_chauffage = 0.0
    occupe = _occupation_par_pas(occ_jour)
    sortie = kwh.copy()
    for d in np.where(occupe.min(axis=1) < 1)[0]:
        if mode == "coupure":
            absent = np.zeros(PAS_PAR_JOUR)
        else:
            poids = MOIS_CHAUFFAGE.get(int(mois[d]), 0.0)
            absent = _jour_absent(talon, surplus, poids, part_chauffage, rng)
        sortie[d] = occupe[d] * kwh[d] + (1 - occupe[d]) * absent
    return sortie


def construire(
    courbes: Courbes,
    graine: int = 0,
    part_rs: float = 0.08,
    part_rp_difficiles: float = 0.07,
) -> Banc:
    rng = np.random.default_rng(graine)
    activite = variables_activite(courbes)
    reserve = np.where(activite["active_day_rate"].to_numpy() >= 1.0)[0]
    n = len(reserve)
    n_rs = int(round(n * part_rs))
    n_diff = int(round(n * part_rp_difficiles))
    melange = rng.permutation(reserve)
    rs, difficiles = melange[:n_rs], melange[n_rs : n_rs + n_diff]
    kwh = courbes.kwh[reserve].copy()
    position = {client: k for k, client in enumerate(reserve)}
    lignes = []
    for client in reserve:
        ligne = {
            "id": courbes.ids[client],
            "type": "RP",
            "profil": "inchangee",
            "mode_absence": "aucun",
            "taux_occupation": 1.0,
        }
        if client in rs or client in difficiles:
            if client in rs:
                profil = str(rng.choice(list(PROFILS_RS), p=list(PROFILS_RS.values())))
                occ = _occupation_rs(profil, courbes.jours, rng)
                mode = "coupure" if rng.random() < 0.15 else "veille"
                ligne["type"] = "RS"
            else:
                choix = list(PROFILS_RP_DIFFICILES)
                profil = str(rng.choice(choix, p=list(PROFILS_RP_DIFFICILES.values())))
                occ = _occupation_rp(profil, courbes.jours, rng)
                mode = str(rng.choice(["coupure", "veille", "eco"]))
            k = position[client]
            kwh[k] = transformer(courbes.kwh[client], courbes.jours, occ, mode, rng)
            ligne.update(profil=profil, mode_absence=mode, taux_occupation=float(occ.mean()))
        lignes.append(ligne)
    return Banc(Courbes(courbes.ids[reserve], courbes.jours, kwh), pd.DataFrame(lignes))
