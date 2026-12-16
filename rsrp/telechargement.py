from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

JEU = "courbes-de-charges-fictives-res2-6-9"
PAGE = f"https://opendata.enedis.fr/datasets/{JEU}"
URL = f"https://opendata.enedis.fr/data-fair/api/v1/datasets/{JEU}/raw"
MD5 = "27351490c25c86e4e5e773d3aa90e9ca"
NOM_ZIP = "RES2-6-9.zip"
NOM_CSV = "RES2-6-9.csv"


def md5(chemin: Path) -> str:
    h = hashlib.md5()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def telecharger(dossier="data", url: str = URL, verifier: bool = True) -> Path:
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    csv = dossier / NOM_CSV
    if csv.exists():
        return csv
    archive = dossier / NOM_ZIP
    if not archive.exists():
        temporaire = archive.with_suffix(".part")
        with urllib.request.urlopen(url) as reponse, open(temporaire, "wb") as sortie:
            shutil.copyfileobj(reponse, sortie)
        temporaire.rename(archive)
    if verifier and md5(archive) != MD5:
        raise ValueError(f"empreinte inattendue pour {archive}, le fichier a peut-être changé")
    with zipfile.ZipFile(archive) as z:
        membre = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(membre) as entree, open(csv, "wb") as sortie:
            shutil.copyfileobj(entree, sortie)
    return csv
