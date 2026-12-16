from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PAS_PAR_JOUR = 48
COLONNES = ("id", "horodate", "valeur")
FUSEAU = "Europe/Paris"


@dataclass
class Courbes:
    ids: np.ndarray
    jours: pd.DatetimeIndex
    kwh: np.ndarray

    @property
    def n_clients(self) -> int:
        return len(self.ids)

    def journalier(self) -> np.ndarray:
        presents = ~np.isnan(self.kwh).all(axis=2)
        total = np.nansum(self.kwh, axis=2)
        return np.where(presents, total, np.nan)

    def selection(self, masque) -> Courbes:
        masque = np.asarray(masque)
        return Courbes(self.ids[masque], self.jours, self.kwh[masque])


def _separateur(source) -> str:
    if hasattr(source, "read"):
        position = source.tell()
        entete = source.readline()
        source.seek(position)
        if isinstance(entete, bytes):
            entete = entete.decode("utf-8", errors="ignore")
    else:
        with open(source, encoding="utf-8", errors="ignore") as f:
            entete = f.readline()
    return ";" if entete.count(";") > entete.count(",") else ","


def lire_csv(source, fuseau: str | None = FUSEAU) -> pd.DataFrame:
    df = pd.read_csv(source, sep=_separateur(source), encoding_errors="ignore")
    df.columns = df.columns.str.strip().str.replace('"', "").str.lower()
    manquantes = set(COLONNES) - set(df.columns)
    if manquantes:
        raise ValueError(f"colonnes manquantes : {sorted(manquantes)}")
    df = df[list(COLONNES)].dropna(subset=["horodate"])
    horodate = pd.to_datetime(df["horodate"], utc=True)
    if fuseau:
        horodate = horodate.dt.tz_convert(fuseau)
    df["horodate"] = horodate.dt.tz_localize(None)
    df["valeur"] = pd.to_numeric(df["valeur"], errors="coerce")
    return df


def depuis_dataframe(df: pd.DataFrame) -> Courbes:
    horodate = df["horodate"].dt.floor("30min")
    jour = horodate.dt.normalize()
    pas = (horodate.dt.hour * 2 + horodate.dt.minute // 30).to_numpy()
    ids, code = np.unique(df["id"].to_numpy(), return_inverse=True)
    jours = pd.date_range(jour.min(), jour.max(), freq="D")
    indice_jour = ((jour - jours[0]).dt.days).to_numpy()
    kwh = np.full((len(ids), len(jours), PAS_PAR_JOUR), np.nan)
    kwh[code, indice_jour, pas] = df["valeur"].to_numpy(dtype=float) * 0.5 / 1000
    return Courbes(ids, jours, kwh)


def charger(chemin, fuseau: str | None = FUSEAU) -> Courbes:
    return depuis_dataframe(lire_csv(chemin, fuseau))


def vers_dataframe(courbes: Courbes) -> pd.DataFrame:
    n, d, s = courbes.kwh.shape
    debut = courbes.jours[0]
    decalages = np.arange(d * s) * pd.Timedelta(minutes=30)
    horodate = pd.DatetimeIndex(debut + decalages).tz_localize("UTC")
    df = pd.DataFrame(
        {
            "id": np.repeat(courbes.ids, d * s),
            "horodate": np.tile(horodate, n),
            "valeur": courbes.kwh.reshape(-1) * 2000,
        }
    )
    return df.dropna(subset=["valeur"])


def ecrire_csv(courbes: Courbes, chemin) -> Path:
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    df = vers_dataframe(courbes)
    df["horodate"] = df["horodate"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    df["valeur"] = df["valeur"].round(1)
    df.to_csv(chemin, index=False)
    return chemin
