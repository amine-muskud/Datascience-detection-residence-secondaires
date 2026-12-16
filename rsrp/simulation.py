from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rsrp.calendrier import VACANCES_SCOLAIRES, weekend
from rsrp.donnees import PAS_PAR_JOUR, Courbes

DEBUT = "2023-11-01"
N_JOURS = 364
HEURES = np.arange(PAS_PAR_JOUR) / 2

CONSO_MOYENNE = 17.0
CONSO_ECART = 2.8

PROFILS_RP = {
    "classique": 0.93,
    "longue_absence": 0.04,
    "emmenagement": 0.03,
}
PROFILS_RS = {
    "weekends_vacances": 0.5,
    "ete": 0.25,
    "location": 0.15,
    "presque_principale": 0.10,
}


@dataclass
class Simulation:
    courbes: Courbes
    verite: pd.DataFrame
    temperature: np.ndarray


def _temperature(jours: pd.DatetimeIndex, rng) -> np.ndarray:
    doy = jours.day_of_year.values
    saisonnier = 12.0 - 7.5 * np.cos(2 * np.pi * (doy - 20) / 365.25)
    bruit = np.zeros(len(jours))
    for i in range(1, len(jours)):
        bruit[i] = 0.8 * bruit[i - 1] + rng.normal(0, 1.6)
    journalier = saisonnier + bruit
    intra = 3.5 * np.sin(2 * np.pi * (HEURES - 9) / 24)
    return journalier[:, None] + intra[None, :]


def _forme(decalage: float, weekend_: bool) -> np.ndarray:
    retard = 1.5 if weekend_ else 0.0
    midi = 1.0 if weekend_ else 0.45
    forme = (
        np.exp(-0.5 * ((HEURES - 7.5 - decalage - retard) / 1.0) ** 2)
        + midi * np.exp(-0.5 * ((HEURES - 12.5) / 1.3) ** 2)
        + 1.7 * np.exp(-0.5 * ((HEURES - 19.5 - decalage) / 1.8) ** 2)
        + 0.08
    )
    return forme / forme.sum()


def _bloc(occ: np.ndarray, debut: int, longueur: int, valeur: bool) -> None:
    debut = max(0, debut)
    occ[debut : min(len(occ), debut + longueur)] = valeur


def _periodes_vacances(jours: pd.DatetimeIndex, zone: str) -> list[tuple[int, int]]:
    periodes = []
    for debut, fin in VACANCES_SCOLAIRES[zone]:
        i = int((pd.Timestamp(debut) - jours[0]).days)
        j = int((pd.Timestamp(fin) - jours[0]).days)
        if j > 0 and i < len(jours):
            periodes.append((max(i, 0), min(j, len(jours))))
    return periodes


def _occupation_rp(profil: str, jours, rng) -> np.ndarray:
    n = len(jours)
    occ = np.ones(n, dtype=bool)
    ete = int((pd.Timestamp("2024-07-06") - jours[0]).days)
    if rng.random() < 0.75:
        _bloc(occ, ete + rng.integers(0, 45), int(rng.integers(7, 22)), False)
    if rng.random() < 0.35:
        noel = int((pd.Timestamp("2023-12-23") - jours[0]).days)
        _bloc(occ, noel + rng.integers(0, 6), int(rng.integers(4, 10)), False)
    samedis = np.where(jours.day_of_week.values == 5)[0]
    for s in samedis:
        if rng.random() < 0.05:
            _bloc(occ, s, 2, False)
    if profil == "longue_absence":
        _bloc(occ, int(rng.integers(0, n - 90)), int(rng.integers(30, 91)), False)
    elif profil == "emmenagement":
        duree = int(rng.integers(20, 121))
        if rng.random() < 0.5:
            _bloc(occ, 0, duree, False)
        else:
            _bloc(occ, n - duree, duree, False)
    return occ


def _occupation_rs(profil: str, jours, rng) -> np.ndarray:
    n = len(jours)
    occ = np.zeros(n, dtype=bool)
    dow = jours.day_of_week.values
    samedis = np.where(dow == 5)[0]
    periodes = _periodes_vacances(jours, str(rng.choice(list("ABC"))))
    ete_debut = int((pd.Timestamp("2024-06-15") - jours[0]).days)
    if profil == "weekends_vacances":
        p_we = rng.uniform(0.35, 0.7)
        for s in samedis:
            if rng.random() < p_we:
                _bloc(occ, s - (1 if rng.random() < 0.5 else 0), 3, True)
        for i, j in periodes:
            if rng.random() < rng.uniform(0.5, 0.9):
                longueur = int(rng.integers(5, 15))
                _bloc(occ, int(rng.integers(i, max(i + 1, j - 3))), longueur, True)
        _bloc(occ, ete_debut + int(rng.integers(15, 50)), int(rng.integers(21, 51)), True)
    elif profil == "ete":
        _bloc(occ, ete_debut + int(rng.integers(0, 30)), int(rng.integers(40, 76)), True)
        for s in samedis:
            if rng.random() < 0.08:
                _bloc(occ, s, 2, True)
    elif profil == "location":
        _bloc(occ, ete_debut + int(rng.integers(0, 15)), int(rng.integers(56, 75)), True)
        for i, j in periodes:
            if rng.random() < 0.7:
                _bloc(occ, i, j - i, True)
        for s in samedis:
            if rng.random() < 0.3:
                _bloc(occ, s - 1, 3, True)
    else:
        occ[:] = True
        _bloc(occ, int(rng.integers(0, 80)), int(rng.integers(30, 100)), False)
        _bloc(occ, int(rng.integers(150, 250)), int(rng.integers(10, 40)), False)
    return occ


def _occupation_par_pas(occ: np.ndarray) -> np.ndarray:
    occ = np.asarray(occ, dtype=bool)
    pas = np.repeat(occ[:, None], PAS_PAR_JOUR, axis=1).astype(float)
    avant = np.r_[occ[0], occ[:-1]]
    apres = np.r_[occ[1:], occ[-1]]
    arrivee = occ & ~avant & apres
    depart = occ & avant & ~apres
    pas[arrivee, :36] = 0.0
    pas[depart, 32:] = 0.0
    return pas


def _client(type_: str, profil: str, jours, temperature, rng) -> tuple[np.ndarray, dict]:
    n = len(jours)
    if type_ == "RP":
        occ_jour = _occupation_rp(profil, jours, rng)
        mode_absence = "coupure" if rng.random() < 0.10 else "eco"
        if profil != "classique":
            mode_absence = "coupure" if rng.random() < 0.5 else "veille"
    else:
        occ_jour = _occupation_rs(profil, jours, rng)
        mode_absence = "coupure" if rng.random() < 0.15 else "veille"
    occ = _occupation_par_pas(occ_jour)

    temp = temperature + rng.normal(0, 1.2)
    electrique = rng.random() < 0.65
    k_chauffage = rng.uniform(0.03, 0.16) if electrique else rng.uniform(0.005, 0.02)
    consigne_jour = rng.uniform(18.0, 20.5)
    consigne = np.where((HEURES >= 6) & (HEURES < 22.5), consigne_jour, consigne_jour - 2)
    hors_gel = electrique and rng.random() < 0.6

    base = np.exp(rng.normal(np.log(0.10), 0.3))
    frigo = 1 + 0.25 * np.sin(2 * np.pi * np.arange(PAS_PAR_JOUR) / 3 + rng.uniform(0, 6))
    activite = rng.uniform(2.5, 6.0)
    decalage = rng.normal(0, 0.7)
    ballon = rng.random() < 0.55
    ballon_en_veille = ballon and rng.random() < 0.4
    ballon_kwh = rng.uniform(3.5, 7.0)
    debut_hc = int(rng.choice([44, 46]))
    clim = rng.uniform(0.08, 0.25) if rng.random() < 0.12 else 0.0
    piscine = rng.random() < 0.05

    we = weekend(jours)
    formes = {False: _forme(decalage, False), True: _forme(decalage, True)}
    kw = np.zeros((n, PAS_PAR_JOUR))
    mois = jours.month.values

    for d in range(n):
        o = occ[d]
        energie = activite * np.exp(rng.normal(0, 0.3)) * (1.1 if we[d] else 1.0)
        kw_activite = energie * formes[bool(we[d])] * 2
        pics = rng.poisson(1.3)
        for _ in range(pics):
            s = int(rng.choice(PAS_PAR_JOUR, p=formes[bool(we[d])]))
            kw_activite[s : s + int(rng.integers(1, 3))] += rng.uniform(1.0, 2.2)

        deficit = np.maximum(0.0, consigne - temp[d])
        kw_chauffage_occ = k_chauffage * deficit
        if mode_absence == "eco":
            kw_chauffage_abs = k_chauffage * np.maximum(0.0, 14.0 - temp[d])
        elif mode_absence == "veille" and hors_gel:
            kw_chauffage_abs = k_chauffage * np.maximum(0.0, 7.0 - temp[d])
        else:
            kw_chauffage_abs = np.zeros(PAS_PAR_JOUR)

        kw_ballon = np.zeros(PAS_PAR_JOUR)
        if ballon:
            besoin = ballon_kwh * (1.15 if mois[d] in (11, 12, 1, 2, 3) else 0.9) * o.mean()
            if mode_absence == "eco" or (mode_absence == "veille" and ballon_en_veille):
                besoin += 0.7 * (1 - o.mean())
            heures = int(np.ceil(besoin / 2.4 * 2))
            for h in range(heures):
                kw_ballon[(debut_hc + h) % PAS_PAR_JOUR] += min(2.4, (besoin - h * 1.2) * 2)

        kw_clim = clim * np.maximum(0.0, temp[d] - 24.0) * ((HEURES > 11) & (HEURES < 23))
        kw_piscine = np.zeros(PAS_PAR_JOUR)
        if piscine and mois[d] in (5, 6, 7, 8, 9):
            kw_piscine[18:34] = 1.1

        kw_base = base * frigo
        if mode_absence == "veille":
            kw_base_abs = kw_base * 0.6
        elif mode_absence == "eco":
            kw_base_abs = kw_base
        else:
            kw_base_abs = np.zeros(PAS_PAR_JOUR)

        cycles = np.exp(rng.normal(0, 0.25, PAS_PAR_JOUR))
        kw_chauffage_occ = kw_chauffage_occ * cycles
        kw_chauffage_abs = kw_chauffage_abs * cycles
        if mode_absence != "coupure":
            for _ in range(rng.poisson(0.4)):
                s = int(rng.integers(0, PAS_PAR_JOUR))
                kw_base_abs = kw_base_abs.copy()
                kw_base_abs[s] += rng.uniform(0.8, 1.5)

        present = kw_base + kw_activite + kw_chauffage_occ + kw_clim
        absent = kw_base_abs + kw_chauffage_abs
        jour_kw = o * present + (1 - o) * absent + kw_ballon
        if mode_absence != "coupure" or o.any():
            jour_kw = jour_kw + kw_piscine
        bruit = np.exp(rng.normal(0, 0.12, PAS_PAR_JOUR))
        kw[d] = np.maximum(jour_kw * bruit, 0.0)

    if mode_absence == "coupure":
        kw[occ_jour == 0] = 0.0
    cible = float(np.clip(rng.normal(CONSO_MOYENNE, CONSO_ECART), 6.0, 26.0))
    reference = kw[occ_jour].sum(axis=1).mean() * 0.5 if occ_jour.any() else 1.0
    kw = kw * cible / reference

    meta = {
        "type": type_,
        "profil": profil,
        "mode_absence": mode_absence,
        "chauffage_electrique": electrique,
        "taux_occupation": float(occ_jour.mean()),
    }
    return kw * 0.5, meta


def simuler(
    n_clients: int = 500,
    part_rs: float = 0.08,
    graine: int = 0,
    debut: str = DEBUT,
    n_jours: int = N_JOURS,
) -> Simulation:
    rng = np.random.default_rng(graine)
    jours = pd.date_range(debut, periods=n_jours, freq="D")
    temperature = _temperature(jours, rng)
    n_rs = int(round(n_clients * part_rs))
    types = np.array(["RS"] * n_rs + ["RP"] * (n_clients - n_rs))
    rng.shuffle(types)
    ids = 10**9 + rng.choice(10**6, size=n_clients, replace=False) * 997_001
    kwh = np.zeros((n_clients, n_jours, PAS_PAR_JOUR))
    lignes = []
    for i, type_ in enumerate(types):
        profils = PROFILS_RS if type_ == "RS" else PROFILS_RP
        profil = str(rng.choice(list(profils), p=list(profils.values())))
        kwh[i], meta = _client(type_, profil, jours, temperature, rng)
        lignes.append({"id": ids[i], **meta})
    verite = pd.DataFrame(lignes)
    return Simulation(Courbes(ids, jours, kwh), verite, temperature.mean(axis=1))
