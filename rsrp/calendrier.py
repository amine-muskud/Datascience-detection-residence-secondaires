from __future__ import annotations

import numpy as np
import pandas as pd

VACANCES_SCOLAIRES = {
    "A": [
        ("2023-10-21", "2023-11-06"),
        ("2023-12-23", "2024-01-08"),
        ("2024-02-17", "2024-03-04"),
        ("2024-04-13", "2024-04-29"),
        ("2024-07-06", "2024-09-02"),
        ("2024-10-19", "2024-11-04"),
    ],
    "B": [
        ("2023-10-21", "2023-11-06"),
        ("2023-12-23", "2024-01-08"),
        ("2024-02-24", "2024-03-11"),
        ("2024-04-20", "2024-05-06"),
        ("2024-07-06", "2024-09-02"),
        ("2024-10-19", "2024-11-04"),
    ],
    "C": [
        ("2023-10-21", "2023-11-06"),
        ("2023-12-23", "2024-01-08"),
        ("2024-02-10", "2024-02-26"),
        ("2024-04-06", "2024-04-22"),
        ("2024-07-06", "2024-09-02"),
        ("2024-10-19", "2024-11-04"),
    ],
}

JOURS_FERIES = [
    "2023-11-01",
    "2023-11-11",
    "2023-12-25",
    "2024-01-01",
    "2024-04-01",
    "2024-05-01",
    "2024-05-08",
    "2024-05-09",
    "2024-05-20",
    "2024-07-14",
    "2024-08-15",
    "2024-11-01",
    "2024-11-11",
    "2024-12-25",
]


def _jours(jours) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(jours)).normalize()


def vacances(jours, zones: str = "ABC") -> np.ndarray:
    idx = _jours(jours)
    masque = np.zeros(len(idx), dtype=bool)
    for zone in zones:
        for debut, fin in VACANCES_SCOLAIRES[zone]:
            masque |= (idx >= pd.Timestamp(debut)) & (idx < pd.Timestamp(fin))
    return masque


def feries(jours) -> np.ndarray:
    idx = _jours(jours)
    return idx.isin(pd.to_datetime(JOURS_FERIES))


def weekend(jours) -> np.ndarray:
    return _jours(jours).day_of_week.values >= 5


def saison(jours) -> np.ndarray:
    mois = _jours(jours).month.values
    noms = np.array(["hiver", "printemps", "ete", "automne"])
    return noms[(mois % 12) // 3]
