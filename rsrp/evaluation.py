from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from rsrp import detection, generation, injection, prevision
from rsrp.donnees import Courbes
from rsrp.variables import VARIABLES_OCCUPATION, variables_activite, variables_occupation

GRAINES = (0, 1, 2, 3, 4)
SEUIL_PROBA = 0.5


def _journal(message: str, debut: float) -> None:
    print(f"{message} ({time.time() - debut:.0f} s)", flush=True)


def analyse_reelle(courbes: Courbes, n_bootstrap: int = 200) -> dict:
    activite = variables_activite(courbes)
    occupation = variables_occupation(courbes)
    kmeans = detection.kmeans_activite(activite)
    effectifs, ari = detection.accord_methodes(activite)
    stabilite, tailles = detection.stabilite_bootstrap(activite, n=n_bootstrap)
    return {
        "activite": activite,
        "occupation": occupation,
        "kmeans_activite": kmeans,
        "effectifs": effectifs,
        "ari": ari,
        "stabilite": stabilite,
        "tailles_bootstrap": tailles,
        "silhouettes": detection.silhouettes(activite),
        "circularite": detection.circularite(activite, kmeans),
    }


def resume_stabilite(stabilite: np.ndarray, tailles: np.ndarray, kmeans: np.ndarray) -> dict:
    normaux = tailles[tailles <= 3 * max(int(kmeans.sum()), 1)]
    if len(normaux) == 0:
        normaux = tailles
    return {
        "rs_kmeans": int(kmeans.sum()),
        "rs_tirage_median": int(np.median(normaux)),
        "rs_tirage_q05": int(np.quantile(normaux, 0.05)),
        "rs_tirage_q95": int(np.quantile(normaux, 0.95)),
        "tirages_hors_sujet": round(float(1 - len(normaux) / len(tailles)), 3),
        "noyau_stable": int((stabilite >= 0.95).sum()),
        "rs_kmeans_instables": int(((stabilite < 0.95) & (kmeans == 1)).sum()),
    }


def bancs(courbes: Courbes, graines=GRAINES) -> list[dict]:
    sortie = []
    for graine in graines:
        banc = injection.construire(courbes, graine=graine)
        sortie.append(
            {
                "graine": graine,
                "banc": banc,
                "activite": variables_activite(banc.courbes),
                "occupation": variables_occupation(banc.courbes),
                "y": (banc.verite["type"] == "RS").astype(int).to_numpy(),
            }
        )
    return sortie


def benchmark(liste_bancs: list[dict]) -> pd.DataFrame:
    resultats = []
    for b in liste_bancs:
        r = detection.comparer_methodes(b["activite"], b["occupation"], b["y"])
        resultats.append(r.assign(graine=b["graine"]))
    return pd.concat(resultats, ignore_index=True)


def resume_benchmark(resultats: pd.DataFrame) -> pd.DataFrame:
    colonnes = ["precision", "rappel", "f1", "pr_auc", "rs_predites"]
    groupes = resultats.groupby(["famille", "methode"], sort=False)[colonnes]
    moyenne = groupes.mean().add_suffix("_moy")
    ecart = groupes.std().add_suffix("_ecart")
    return pd.concat([moyenne, ecart], axis=1).reset_index()


def detail_profils(b: dict) -> pd.DataFrame:
    X = b["occupation"][VARIABLES_OCCUPATION].to_numpy(dtype=float)
    modele = detection.modeles_supervises()["Random Forest"]
    proba = detection.predictions_croisees(modele, X, b["y"])
    methodes = {
        "K-Means, variables d'activité": detection.kmeans_activite(b["activite"]),
        "K-Means, variables d'occupation": detection.kmeans_occupation(b["occupation"]),
        "Random Forest, variables d'occupation": (proba >= SEUIL_PROBA).astype(int),
    }
    blocs = []
    for nom, pred in methodes.items():
        detail = detection.detail_par_profil(b["banc"].verite, pred)
        blocs.append(detail.assign(methode=nom))
    return pd.concat(blocs, ignore_index=True)


def _categorie(ligne) -> str:
    if ligne["type"] == "RP":
        return "RP normale" if ligne["profil"] == "inchangee" else "RP avec longue absence"
    if ligne["mode_absence"] == "coupure":
        return "RS, compteur coupé"
    noms = {
        "weekends_vacances": "RS week-ends et vacances",
        "ete": "RS l'été",
        "location": "RS en location",
        "presque_principale": "RS presque principale",
    }
    return noms[ligne["profil"]]


def detail_categories(liste_bancs: list[dict]) -> pd.DataFrame:
    detail = pd.concat([detail_profils(b) for b in liste_bancs], ignore_index=True)
    detail["categorie"] = detail.apply(_categorie, axis=1)
    agrege = detail.groupby(["methode", "categorie"], sort=False)[["logements", "detectes"]].sum()
    agrege["part_detectee"] = agrege["detectes"] / agrege["logements"]
    return agrege.reset_index()


def apprentissage(b: dict, repetitions: int = 20) -> pd.DataFrame:
    X = b["occupation"][VARIABLES_OCCUPATION].to_numpy(dtype=float)
    return detection.courbe_apprentissage(X, b["y"], repetitions=repetitions)


def score_reel(
    courbes: Courbes, occupation_reelle: pd.DataFrame, liste_bancs: list[dict], plis: int = 5
) -> np.ndarray:
    ids = np.asarray(courbes.ids)
    reserve = np.asarray(liste_bancs[0]["banc"].verite["id"])
    rng = np.random.default_rng(0)
    pli = dict(zip(rng.permutation(reserve), np.arange(len(reserve)) % plis, strict=True))
    X_reel = occupation_reelle.set_index("id").loc[ids, VARIABLES_OCCUPATION].to_numpy(float)
    pli_reel = np.array([pli.get(i, -1) for i in ids])
    X = np.vstack([b["occupation"][VARIABLES_OCCUPATION].to_numpy(float) for b in liste_bancs])
    y = np.concatenate([b["y"] for b in liste_bancs])
    pli_banc = np.concatenate([[pli[i] for i in b["banc"].verite["id"]] for b in liste_bancs])
    proba = np.zeros(len(ids))
    hors_reserve = pli_reel == -1
    for k in range(plis):
        modele = RandomForestClassifier(
            n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=k, n_jobs=-1
        ).fit(X[pli_banc != k], y[pli_banc != k])
        p = modele.predict_proba(X_reel)[:, 1]
        proba[pli_reel == k] = p[pli_reel == k]
        proba[hors_reserve] += p[hors_reserve] / plis
    return proba


def synthese_reelle(analyse: dict, proba: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "id": analyse["activite"]["id"],
            "kmeans_activite": analyse["kmeans_activite"],
            "kmeans_occupation": detection.kmeans_occupation(analyse["occupation"]),
            "proba_rs": proba,
            "stabilite_kmeans": analyse["stabilite"],
            "part_jours_vides": analyse["occupation"]["part_jours_vides"],
            "active_day_rate": analyse["activite"]["active_day_rate"],
        }
    )
    df["modele_supervise"] = (df["proba_rs"] >= SEUIL_PROBA).astype(int)
    df["votes"] = df[["kmeans_activite", "kmeans_occupation", "modele_supervise"]].sum(axis=1)
    return df


def prevision_reelle(courbes: Courbes, residence_secondaire: np.ndarray):
    jeu = prevision.jeu_prevision(courbes, residence_secondaire)
    return prevision.evaluer(jeu)


def generation_reelle(courbes: Courbes, residence_secondaire: np.ndarray, graine: int = 1):
    lignes = []
    exemples = {}
    for groupe, masque in [("RP", residence_secondaire == 0), ("RS", residence_secondaire == 1)]:
        for saison in ("hiver", "ete"):
            reels = generation.jours_du_groupe(courbes, masque, saison)
            if len(reels) < 50:
                continue
            generateurs = {
                "profil_moyen": generation.GenerateurProfilMoyen(),
                "acp_gmm": generation.GenerateurMelange(),
            }
            for nom, gen in generateurs.items():
                faux = gen.fit(reels).sample(len(reels), graine=graine)
                metriques = generation.comparer(reels, faux)
                lignes.append({"groupe": groupe, "saison": saison, "generateur": nom, **metriques})
                exemples[(groupe, saison, nom)] = faux
            exemples[(groupe, saison, "reel")] = reels
    return pd.DataFrame(lignes), exemples


def tout(courbes: Courbes, graines=GRAINES, n_bootstrap: int = 200, rapide: bool = False) -> dict:
    debut = time.time()
    analyse = analyse_reelle(courbes, n_bootstrap=n_bootstrap)
    _journal("analyse des vraies courbes terminée", debut)
    liste = bancs(courbes, graines)
    _journal(f"{len(liste)} bancs d'essai construits", debut)
    resultats = benchmark(liste)
    _journal("comparaison des méthodes terminée", debut)
    profils = detail_categories(liste)
    courbe = apprentissage(liste[0], repetitions=5 if rapide else 20)
    _journal("détail par profil et courbe d'apprentissage terminés", debut)
    proba = score_reel(courbes, analyse["occupation"], liste)
    synthese = synthese_reelle(analyse, proba)
    _journal("score des vraies courbes terminé", debut)
    prev, details_prev = prevision_reelle(courbes, analyse["kmeans_activite"])
    _journal("prévision terminée", debut)
    gen, exemples = generation_reelle(courbes, analyse["kmeans_activite"])
    _journal("génération terminée", debut)
    return {
        "courbes": courbes,
        "analyse": analyse,
        "bancs": liste,
        "benchmark": resultats,
        "resume_benchmark": resume_benchmark(resultats),
        "profils": profils,
        "apprentissage": courbe,
        "synthese": synthese,
        "prevision": prev,
        "details_prevision": details_prev,
        "generation": gen,
        "exemples_generation": exemples,
    }
