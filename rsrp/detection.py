from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from rsrp.variables import VARIABLES_ACTIVITE, VARIABLES_OCCUPATION


def _normaliser(df: pd.DataFrame, colonnes) -> np.ndarray:
    return StandardScaler().fit_transform(df[colonnes].fillna(0).to_numpy(dtype=float))


def _groupe_rs(groupes: np.ndarray, indicateur: pd.Series, plus_petit: bool) -> np.ndarray:
    moyennes = indicateur.groupby(groupes).mean()
    choisi = moyennes.idxmin() if plus_petit else moyennes.idxmax()
    return (groupes == choisi).astype(int)


def kmeans_activite(variables: pd.DataFrame, graine: int = 42) -> np.ndarray:
    X = _normaliser(variables, VARIABLES_ACTIVITE)
    groupes = KMeans(2, random_state=graine, n_init=20).fit_predict(X)
    return _groupe_rs(groupes, variables["active_day_rate"], plus_petit=True)


def gmm_activite(variables: pd.DataFrame, graine: int = 0) -> np.ndarray:
    X = _normaliser(variables, VARIABLES_ACTIVITE)
    groupes = GaussianMixture(2, random_state=graine, n_init=5).fit_predict(X)
    return _groupe_rs(groupes, variables["active_day_rate"], plus_petit=True)


def ward_activite(variables: pd.DataFrame) -> np.ndarray:
    X = _normaliser(variables, VARIABLES_ACTIVITE)
    groupes = AgglomerativeClustering(2).fit_predict(X)
    return _groupe_rs(groupes, variables["active_day_rate"], plus_petit=True)


def regle_jours_nuls(variables: pd.DataFrame, seuil: float = 0.93) -> np.ndarray:
    return (variables["active_day_rate"] <= seuil).astype(int).to_numpy()


def kmeans_occupation(variables: pd.DataFrame, graine: int = 42) -> np.ndarray:
    X = _normaliser(variables, VARIABLES_OCCUPATION)
    groupes = KMeans(2, random_state=graine, n_init=20).fit_predict(X)
    return _groupe_rs(groupes, variables["part_jours_vides"], plus_petit=False)


def scores(y_vrai, y_pred, y_score=None) -> dict:
    y_vrai = np.asarray(y_vrai)
    y_pred = np.asarray(y_pred)
    vn, fp, fn, vp = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()
    resultat = {
        "precision": precision_score(y_vrai, y_pred, zero_division=0),
        "rappel": recall_score(y_vrai, y_pred, zero_division=0),
        "f1": f1_score(y_vrai, y_pred, zero_division=0),
        "rs_predites": int(y_pred.sum()),
        "vp": int(vp),
        "fp": int(fp),
        "fn": int(fn),
        "vn": int(vn),
    }
    if y_score is not None:
        resultat["pr_auc"] = average_precision_score(y_vrai, y_score)
    return resultat


def modeles_supervises(graine: int = 42) -> dict:
    return {
        "Régression logistique": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=graine
        ),
        "Réseau de neurones": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=graine),
        ),
    }


def predictions_croisees(modele, X, y, graine: int = 0) -> np.ndarray:
    cv = StratifiedKFold(5, shuffle=True, random_state=graine)
    return cross_val_predict(modele, X, y, cv=cv, method="predict_proba")[:, 1]


def comparer_methodes(activite: pd.DataFrame, occupation: pd.DataFrame, y) -> pd.DataFrame:
    lignes = []
    non_supervise = {
        "K-Means, variables d'activité": (kmeans_activite(activite), None),
        "GMM, variables d'activité": (gmm_activite(activite), None),
        "Règle 7 % de jours à zéro": (regle_jours_nuls(activite), 1 - activite["active_day_rate"]),
        "K-Means, variables d'occupation": (kmeans_occupation(occupation), None),
    }
    for nom, (pred, score) in non_supervise.items():
        lignes.append({"methode": nom, "famille": "non supervisée", **scores(y, pred, score)})
    for jeu, df, colonnes in [
        ("activité", activite, VARIABLES_ACTIVITE),
        ("occupation", occupation, VARIABLES_OCCUPATION),
    ]:
        X = df[colonnes].fillna(0).to_numpy(dtype=float)
        for nom, modele in modeles_supervises().items():
            proba = predictions_croisees(modele, X, y)
            lignes.append(
                {
                    "methode": f"{nom}, variables d'{jeu}",
                    "famille": "supervisée",
                    **scores(y, (proba >= 0.5).astype(int), proba),
                }
            )
    return pd.DataFrame(lignes)


def detail_par_profil(verite: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    df = verite.assign(detecte=np.asarray(pred))
    return (
        df.groupby(["type", "profil", "mode_absence"])
        .agg(logements=("detecte", "size"), detectes=("detecte", "sum"))
        .assign(part_detectee=lambda d: d["detectes"] / d["logements"])
        .reset_index()
    )


def courbe_apprentissage(
    X: np.ndarray,
    y: np.ndarray,
    tailles=(20, 40, 80, 160, 320),
    repetitions: int = 20,
    graine: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(graine)
    idx_rs = np.where(y == 1)[0]
    idx_rp = np.where(y == 0)[0]
    part = len(idx_rs) / len(y)
    lignes = []
    for taille in tailles:
        if taille >= len(y):
            continue
        for r in range(repetitions):
            n_rs = max(2, int(round(taille * part)))
            choix = np.r_[
                rng.choice(idx_rs, n_rs, replace=False),
                rng.choice(idx_rp, taille - n_rs, replace=False),
            ]
            reste = np.setdiff1d(np.arange(len(y)), choix)
            modele = RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=r
            ).fit(X[choix], y[choix])
            pred = modele.predict(X[reste])
            lignes.append(
                {
                    "etiquettes": taille,
                    "f1": f1_score(y[reste], pred, zero_division=0),
                    "precision": precision_score(y[reste], pred, zero_division=0),
                    "rappel": recall_score(y[reste], pred, zero_division=0),
                }
            )
    return pd.DataFrame(lignes)


def stabilite_bootstrap(
    variables: pd.DataFrame, n: int = 200, graine: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(graine)
    X = _normaliser(variables, VARIABLES_ACTIVITE)
    actif = variables["active_day_rate"].to_numpy()
    compte = np.zeros(len(variables))
    tailles = np.zeros(n, dtype=int)
    for b in range(n):
        tirage = rng.integers(0, len(X), len(X))
        groupes = KMeans(2, random_state=b, n_init=5).fit(X[tirage]).predict(X)
        moyennes = [actif[groupes == g].mean() if (groupes == g).any() else 1.0 for g in (0, 1)]
        rs = groupes == int(np.argmin(moyennes))
        compte += rs
        tailles[b] = rs.sum()
    return compte / n, tailles


def accord_methodes(variables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    methodes = {
        "K-Means": kmeans_activite(variables),
        "GMM": gmm_activite(variables),
        "Ward": ward_activite(variables),
        "Règle 7 %": regle_jours_nuls(variables),
    }
    effectifs = pd.DataFrame(
        {"methode": list(methodes), "rs_trouvees": [int(v.sum()) for v in methodes.values()]}
    )
    noms = list(methodes)
    ari = pd.DataFrame(
        [[adjusted_rand_score(methodes[a], methodes[b]) for b in noms] for a in noms],
        index=noms,
        columns=noms,
    )
    return effectifs, ari


def silhouettes(variables: pd.DataFrame, ks=range(2, 9)) -> pd.DataFrame:
    X = _normaliser(variables, VARIABLES_ACTIVITE)
    lignes = []
    for k in ks:
        km = KMeans(k, random_state=42, n_init=10).fit(X)
        lignes.append(
            {"k": k, "inertie": km.inertia_, "silhouette": silhouette_score(X, km.labels_)}
        )
    return pd.DataFrame(lignes)


def circularite(variables: pd.DataFrame, etiquettes: np.ndarray) -> pd.DataFrame:
    X = variables[VARIABLES_ACTIVITE].fillna(0).to_numpy(dtype=float)
    modeles = dict(modeles_supervises())
    modeles["Arbre à une seule question"] = DecisionTreeClassifier(max_depth=1, random_state=0)
    lignes = []
    for nom, modele in modeles.items():
        proba = predictions_croisees(modele, X, etiquettes)
        lignes.append({"modele": nom, **scores(etiquettes, (proba >= 0.5).astype(int), proba)})
    return pd.DataFrame(lignes)
