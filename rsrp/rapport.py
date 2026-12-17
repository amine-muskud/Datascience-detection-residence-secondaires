from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rsrp import evaluation, figures
from rsrp.donnees import Courbes

ORDRE_CATEGORIES = [
    "RS, compteur coupé",
    "RS week-ends et vacances",
    "RS l'été",
    "RS en location",
    "RS presque principale",
    "RP avec longue absence",
    "RP normale",
]


def _tableau(df: pd.DataFrame, colonnes: dict, decimales: int = 2) -> str:
    vue = df[list(colonnes)].rename(columns=colonnes)
    lignes = ["| " + " | ".join(vue.columns) + " |", "|" + "---|" * len(vue.columns)]
    for ligne in vue.to_dict(orient="records"):
        cellules = []
        for v in ligne.values():
            if isinstance(v, (float, np.floating)):
                cellules.append("" if np.isnan(v) else f"{v:.{decimales}f}")
            else:
                cellules.append(str(v))
        lignes.append("| " + " | ".join(cellules) + " |")
    return "\n".join(lignes)


def _plus_ou_moins(resume: pd.DataFrame) -> pd.DataFrame:
    vue = resume.copy()
    for m in ("precision", "rappel", "f1", "pr_auc"):
        vue[m] = [
            "" if np.isnan(a) else f"{a:.2f} ± {b:.2f}"
            for a, b in zip(vue[f"{m}_moy"], vue[f"{m}_ecart"], strict=True)
        ]
    vue["rs_predites"] = vue["rs_predites_moy"].round(0).astype(int)
    return vue


def _exemple_injection(resultats: dict) -> tuple[str, int, np.ndarray]:
    b = resultats["bancs"][0]
    verite = b["banc"].verite
    choix = verite[(verite["type"] == "RS") & (verite["mode_absence"] == "veille")]
    prioritaire = choix[choix["profil"] == "weekends_vacances"]
    ligne = (prioritaire if len(prioritaire) else choix).index[0]
    return verite.loc[ligne, "id"], ligne, b["banc"].courbes.kwh[ligne]


def figures_toutes(resultats: dict, courbes: Courbes, dossier) -> list[Path]:
    analyse = resultats["analyse"]
    synthese = resultats["synthese"]
    resume = resultats["resume_benchmark"]
    chemins = [figures.conso_annee(courbes, dossier)]
    ident, _, apres = _exemple_injection(resultats)
    position = {i: k for k, i in enumerate(courbes.ids)}
    avant = courbes.kwh[position[ident]]
    panneaux = [
        ("Vraie courbe Enedis\n(résidence principale)", avant),
        ("Le même logement\ntransformé en RS", apres),
    ]
    consensus = synthese.sort_values(["votes", "proba_rs"], ascending=False).iloc[0]
    if consensus["votes"] >= 2:
        panneaux.append(
            ("RS probable dans\nles données Enedis", courbes.kwh[position[consensus["id"]]])
        )
    chemins.append(figures.carte_courbes(panneaux, courbes.jours, dossier, "exemple_courbes.png"))
    chemins.append(
        figures.methodes_reel(
            analyse["effectifs"],
            int(synthese["kmeans_occupation"].sum()),
            int(synthese["modele_supervise"].sum()),
            analyse["tailles_bootstrap"],
            dossier,
        )
    )
    chemins.append(figures.banc_f1(resume, dossier))
    chemins.append(figures.detail_profils(resultats["profils"], dossier))
    f1 = resume.set_index("methode")["f1_moy"]
    references = {
        "K-Means occupation, sans étiquette": f1["K-Means, variables d'occupation"],
        "K-Means, variables d'activité": f1["K-Means, variables d'activité"],
    }
    chemins.append(figures.apprentissage(resultats["apprentissage"], references, dossier))
    chemins.append(figures.prevision(resultats["prevision"], dossier))
    for groupe, saison in [("RP", "hiver"), ("RS", "hiver")]:
        if (groupe, saison, "reel") in resultats["exemples_generation"]:
            chemins.append(
                figures.generation(resultats["exemples_generation"], groupe, saison, dossier)
            )
    return chemins


def ecrire(resultats: dict, dossier, source: str) -> list[Path]:
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    analyse = resultats["analyse"]
    synthese = resultats["synthese"]
    stabilite = evaluation.resume_stabilite(
        analyse["stabilite"], analyse["tailles_bootstrap"], analyse["kmeans_activite"]
    )
    resume = _plus_ou_moins(resultats["resume_benchmark"])
    banc = resultats["bancs"][0]
    votes = synthese["votes"].value_counts().reindex(range(4), fill_value=0)
    courbe = resultats["apprentissage"].groupby("etiquettes")[["precision", "rappel", "f1"]].mean()
    profils = resultats["profils"].pivot(
        index="categorie", columns="methode", values="part_detectee"
    )
    sections = [
        "# Résultats",
        f"Source des courbes : {source}. "
        f"{len(synthese)} logements, {len(resultats['courbes'].jours)} jours.",
        "## 1. Clustering sur les vraies courbes",
        _tableau(analyse["effectifs"], {"methode": "Méthode", "rs_trouvees": "RS trouvées"}),
        "Accord entre méthodes (indice de Rand ajusté, 1 = mêmes groupes) :",
        _tableau(
            analyse["ari"].reset_index().rename(columns={"index": "methode"}),
            {"methode": "", **{c: c for c in analyse["ari"].columns}},
        ),
        "Stabilité de K-Means sur des tirages avec remise :",
        _tableau(
            pd.DataFrame([stabilite]),
            {
                "rs_kmeans": "RS sur toutes les données",
                "rs_tirage_median": "Médiane par tirage",
                "rs_tirage_q05": "5 % des tirages sous",
                "rs_tirage_q95": "5 % des tirages au-dessus",
                "tirages_hors_sujet": "Tirages qui coupent ailleurs",
                "noyau_stable": "RS dans 95 % des tirages",
                "rs_kmeans_instables": "RS K-Means instables",
            },
        ),
        "Silhouette selon le nombre de groupes :",
        _tableau(analyse["silhouettes"], {"k": "k", "silhouette": "Silhouette"}),
        "Contrôle de circularité, classifieurs entraînés sur les étiquettes K-Means :",
        _tableau(
            analyse["circularite"],
            {"modele": "Modèle", "precision": "Précision", "rappel": "Rappel", "f1": "F1"},
        ),
        "## 2. Banc d'essai avec RS cachées dans de vraies courbes",
        f"{len(resultats['bancs'])} bancs, {len(banc['y'])} logements par banc dont "
        f"{int(banc['y'].sum())} RS.",
        _tableau(
            resume,
            {
                "famille": "Famille",
                "methode": "Méthode",
                "precision": "Précision",
                "rappel": "Rappel",
                "f1": "F1",
                "pr_auc": "PR-AUC",
                "rs_predites": "RS prédites",
            },
        ),
        "Part de logements classés RS par catégorie (5 bancs cumulés) :",
        _tableau(
            profils.reindex(ORDRE_CATEGORIES).dropna(how="all").reset_index(),
            {"categorie": "Catégorie", **{c: c for c in profils.columns}},
        ),
        "Courbe d'apprentissage (Random Forest, variables d'occupation) :",
        _tableau(
            courbe.reset_index(),
            {"etiquettes": "Étiquettes", "precision": "Précision", "rappel": "Rappel", "f1": "F1"},
        ),
        "## 3. Retour sur les vraies courbes",
        _tableau(
            pd.DataFrame(
                {
                    "methode": [
                        "K-Means, variables d'activité",
                        "K-Means, variables d'occupation",
                        "Modèle entraîné sur le banc",
                    ],
                    "rs": [
                        int(synthese["kmeans_activite"].sum()),
                        int(synthese["kmeans_occupation"].sum()),
                        int(synthese["modele_supervise"].sum()),
                    ],
                }
            ),
            {"methode": "Méthode", "rs": "RS trouvées"},
        ),
        "Nombre de méthodes qui votent RS :",
        _tableau(
            votes.rename_axis("votes").reset_index(name="logements"),
            {"votes": "Votes", "logements": "Logements"},
        ),
        "## 4. Prévision de la consommation du lendemain",
        _tableau(
            resultats["prevision"],
            {
                "modele": "Modèle",
                "mae": "MAE",
                "rmse": "RMSE",
                "r2": "R²",
                "gain_vs_veille": "Gain vs J-1",
                "mae_rp": "MAE RP",
                "mae_rs": "MAE RS",
            },
            3,
        ),
        "## 5. Génération de courbes",
        _tableau(
            resultats["generation"],
            {
                "groupe": "Groupe",
                "saison": "Saison",
                "generateur": "Générateur",
                "mae_profil_moyen": "MAE profil moyen",
                "mae_ecart_type": "MAE écart type",
                "wasserstein_total_jour": "Wasserstein total",
                "part_jours_vides_reels": "Jours vides réels",
                "part_jours_vides_generes": "Jours vides générés",
                "auc_discriminateur": "AUC discriminateur",
            },
            3,
        ),
    ]
    markdown = dossier / "resultats.md"
    markdown.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    brut = {
        "source": source,
        "stabilite": stabilite,
        "effectifs": analyse["effectifs"].to_dict(orient="records"),
        "benchmark": resultats["resume_benchmark"].to_dict(orient="records"),
        "apprentissage": courbe.reset_index().to_dict(orient="records"),
        "vrais_logements": {
            "kmeans_activite": int(synthese["kmeans_activite"].sum()),
            "kmeans_occupation": int(synthese["kmeans_occupation"].sum()),
            "modele_supervise": int(synthese["modele_supervise"].sum()),
            "votes": {int(k): int(v) for k, v in votes.items()},
        },
        "prevision": resultats["prevision"].to_dict(orient="records"),
        "generation": resultats["generation"].to_dict(orient="records"),
    }
    json_ = dossier / "resultats.json"
    json_.write_text(
        json.dumps(brut, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    liste = dossier / "rs_probables.csv"
    colonnes = [
        "id",
        "votes",
        "proba_rs",
        "kmeans_activite",
        "kmeans_occupation",
        "modele_supervise",
        "stabilite_kmeans",
        "part_jours_vides",
        "active_day_rate",
    ]
    synthese[synthese["votes"] >= 2].sort_values(["votes", "proba_rs"], ascending=False)[
        colonnes
    ].round(3).to_csv(liste, index=False)
    return [markdown, json_, liste]
