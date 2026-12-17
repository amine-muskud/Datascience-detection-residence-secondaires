from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from rsrp import calendrier
from rsrp.donnees import Courbes

BLEU = "#257de0"
ORANGE = "#f47230"
VERT = "#00b894"
ENCRE = "#191919"
ENCRE_2 = "#666666"
GRILLE = "#e7e7e7"
AXE = "#c2c2c2"
BANDE = "#f1f1f1"
RAMPE = LinearSegmentedColormap.from_list(
    "bleus", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": ENCRE,
        "axes.labelcolor": ENCRE_2,
        "axes.edgecolor": AXE,
        "axes.linewidth": 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "xtick.color": ENCRE_2,
        "ytick.color": ENCRE_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": GRILLE,
        "grid.linewidth": 1,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)

MOIS = ["jan", "fév", "mar", "avr", "mai", "juin", "juil", "août", "sep", "oct", "nov", "déc"]


def _sauver(fig, dossier, nom: str) -> Path:
    chemin = Path(dossier) / nom
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin)
    plt.close(fig)
    return chemin


def _grille(ax, axe: str = "y") -> None:
    ax.grid(True, axis=axe)
    ax.set_axisbelow(True)


def _barres_h(
    ax, etiquettes, valeurs, couleurs, erreurs=None, format_="{:.2f}", dedans=False
) -> None:
    y = np.arange(len(etiquettes))[::-1]
    ax.barh(
        y,
        valeurs,
        height=0.55,
        color=couleurs,
        xerr=erreurs,
        error_kw={"ecolor": ENCRE_2, "elinewidth": 1, "capsize": 0},
    )
    ax.set_yticks(y, etiquettes)
    ax.tick_params(axis="y", colors=ENCRE)
    decalage = 0.01 * max(np.max(valeurs), 1e-9)
    for yi, v, e in zip(y, valeurs, erreurs if erreurs is not None else [0] * len(y), strict=True):
        if dedans:
            ax.text(
                v - 2 * decalage,
                yi,
                format_.format(v),
                va="center",
                ha="right",
                fontsize=9,
                color="white",
                fontweight="bold",
            )
        else:
            ax.text(v + e + decalage, yi, format_.format(v), va="center", fontsize=9, color=ENCRE)
    ax.spines["left"].set_visible(False)
    _grille(ax, "x")


def _mois_en_abscisse(ax, jours) -> None:
    debuts = [j for j in jours if j.day == 1]
    ax.set_xticks(debuts, [MOIS[j.month - 1] for j in debuts])


def conso_annee(courbes: Courbes, dossier) -> Path:
    journalier = np.nanmean(courbes.journalier(), axis=0)
    jours = courbes.jours
    vac = calendrier.vacances(jours, zones="ABC")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    debut = None
    for k, v in enumerate(list(vac) + [False]):
        if v and debut is None:
            debut = k
        if not v and debut is not None:
            a.axvspan(jours[debut], jours[k - 1], color=BANDE, lw=0)
            debut = None
    a.plot(jours, journalier, color=BLEU, lw=1.6)
    _mois_en_abscisse(a, jours)
    a.set_ylabel("kWh par jour")
    a.set_title("Consommation moyenne d'un logement, jour par jour")
    a.text(
        0.99,
        0.97,
        "zones grises : vacances scolaires",
        transform=a.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=ENCRE_2,
    )
    _grille(a)
    saisons = calendrier.saison(jours)
    heures = np.arange(48) / 2
    for nom, couleur, libelle in [("hiver", BLEU, "hiver"), ("ete", ORANGE, "été")]:
        profil = np.nanmean(courbes.kwh[:, saisons == nom, :], axis=(0, 1)) * 2
        b.plot(heures, profil, color=couleur, lw=2)
        b.text(heures[-1] + 0.3, profil[-1], libelle, va="center", fontsize=9, color=ENCRE)
    b.set_xticks([0, 6, 12, 18, 24], ["0 h", "6 h", "12 h", "18 h", "24 h"])
    b.set_xlim(0, 26)
    b.set_ylabel("kW moyens")
    b.set_title("Journée type")
    _grille(b)
    fig.tight_layout()
    return _sauver(fig, dossier, "conso_annee.png")


def carte_courbes(panneaux: list[tuple[str, np.ndarray]], jours, dossier, nom: str) -> Path:
    vmax = np.nanpercentile(np.concatenate([p[1].ravel() for p in panneaux]), 99) * 2
    fig, axes = plt.subplots(1, len(panneaux), figsize=(3.6 * len(panneaux), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (titre, kwh) in zip(axes, panneaux, strict=True):
        image = ax.imshow(
            kwh * 2,
            aspect="auto",
            cmap=RAMPE,
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
            extent=[0, 24, len(jours), 0],
        )
        ax.set_title(titre, fontsize=10, loc="center")
        ax.set_xticks([0, 6, 12, 18, 24], ["0 h", "6 h", "12 h", "18 h", "24 h"])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    debuts = [k for k, j in enumerate(jours) if j.day == 1]
    axes[0].set_yticks(
        debuts, [f"{MOIS[jours[k].month - 1]} {jours[k].year % 100:02d}" for k in debuts]
    )
    barre = fig.colorbar(image, ax=axes, shrink=0.8, pad=0.02)
    barre.set_label("puissance moyenne (kW)", color=ENCRE_2)
    barre.outline.set_visible(False)
    return _sauver(fig, dossier, nom)


def methodes_reel(effectifs, n_occupation: int, n_supervise: int, tailles, dossier) -> Path:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    libelles = {
        "K-Means": "K-Means, variables d'activité",
        "GMM": "Mélange gaussien",
        "Ward": "Classification hiérarchique",
        "Règle 7 %": "Règle « plus de 7 % de jours à zéro »",
    }
    noms = [libelles[m] for m in effectifs["methode"]]
    noms += ["K-Means, variables d'occupation", "Modèle entraîné sur le banc d'essai"]
    valeurs = list(effectifs["rs_trouvees"]) + [n_occupation, n_supervise]
    couleurs = [ORANGE] * len(effectifs) + [BLEU, BLEU]
    _barres_h(a, noms, valeurs, couleurs, format_="{:.0f}")
    a.set_xlabel("logements classés en résidence secondaire (sur 500)")
    a.set_title("Le nombre de RS dépend de la méthode")
    tailles = np.asarray(tailles)
    limite = 3 * int(effectifs["rs_trouvees"].iloc[0])
    proches = tailles[tailles <= limite]
    b.hist(proches, bins=np.arange(0, limite + 2, 2), color=ORANGE, rwidth=0.85)
    b.set_xlabel("RS trouvées par K-Means sur un tirage")
    b.set_ylabel("nombre de tirages")
    b.set_title(f"K-Means relancé sur {len(tailles)} tirages")
    loin = tailles[tailles > limite]
    if len(loin):
        plancher = int(loin.min() // 10 * 10)
        b.text(
            0.98,
            0.6,
            f"et {len(loin)} tirages où\nle groupe « RS »\ndépasse {plancher}\nlogements",
            transform=b.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color=ENCRE_2,
        )
    _grille(b)
    fig.tight_layout()
    return _sauver(fig, dossier, "methodes_reel.png")


def banc_f1(resume, dossier) -> Path:
    resume = resume.sort_values("f1_moy")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    couleurs = [BLEU if f == "supervisée" else ORANGE for f in resume["famille"]]
    _barres_h(
        ax,
        list(resume["methode"])[::-1],
        resume["f1_moy"].to_numpy()[::-1],
        couleurs[::-1],
        resume["f1_ecart"].to_numpy()[::-1],
    )
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 sur les RS (moyenne de 5 bancs d'essai, trait = écart type)")
    ax.set_title("Qui retrouve les résidences secondaires cachées ?")
    ax.scatter([], [], marker="s", s=60, color=ORANGE, label="sans étiquette")
    ax.scatter([], [], marker="s", s=60, color=BLEU, label="avec étiquettes (validation croisée)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _sauver(fig, dossier, "banc_f1.png")


def detail_profils(profils, dossier) -> Path:
    ordre = [
        "RS, compteur coupé",
        "RS week-ends et vacances",
        "RS l'été",
        "RS en location",
        "RS presque principale",
        "RP avec longue absence",
        "RP normale",
    ]
    methodes = [
        ("K-Means, variables d'activité", ORANGE, "K-Means, variables d'activité"),
        ("K-Means, variables d'occupation", VERT, "K-Means, variables d'occupation"),
        ("Random Forest, variables d'occupation", BLEU, "Random Forest, variables d'occupation"),
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(ordre))[::-1]
    hauteur = 0.24
    for k, (methode, couleur, libelle) in enumerate(methodes):
        bloc = profils[profils["methode"] == methode].set_index("categorie")
        valeurs = [bloc["part_detectee"].get(c, np.nan) * 100 for c in ordre]
        ax.barh(
            y + (1 - k) * (hauteur + 0.03), valeurs, height=hauteur, color=couleur, label=libelle
        )
    effectifs = profils.groupby("categorie")["logements"].first()
    ax.set_yticks(y, [f"{c}  (n = {effectifs.get(c, 0)})" for c in ordre])
    ax.tick_params(axis="y", colors=ENCRE)
    ax.axhline(1.5, color=AXE, lw=1)
    ax.set_xlim(0, 105)
    ax.set_xlabel("% de logements classés RS (5 bancs cumulés)")
    ax.set_title("Ce que chaque méthode attrape, profil par profil")
    ax.spines["left"].set_visible(False)
    _grille(ax, "x")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return _sauver(fig, dossier, "detail_profils.png")


def apprentissage(courbe, references: dict, dossier) -> Path:
    groupes = courbe.groupby("etiquettes")["f1"]
    moyenne = groupes.mean()
    bas, haut = groupes.quantile(0.1), groupes.quantile(0.9)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(moyenne.index, bas, haut, color=BLEU, alpha=0.1, lw=0)
    ax.plot(
        moyenne.index,
        moyenne,
        color=BLEU,
        lw=2,
        marker="o",
        ms=6,
        markeredgecolor="white",
        markeredgewidth=2,
    )
    for x, v in moyenne.items():
        ax.text(x, v + 0.04, f"{v:.2f}", ha="center", fontsize=9)
    for nom, valeur in references.items():
        ax.axhline(valeur, color=ENCRE_2, lw=1.5, ls=(0, (6, 4)))
        ax.text(
            moyenne.index.max(),
            valeur + 0.015,
            f"{nom} : {valeur:.2f}",
            ha="right",
            fontsize=9,
            color=ENCRE_2,
        )
    ax.set_xscale("log")
    ax.set_xticks(list(moyenne.index), [str(int(x)) for x in moyenne.index])
    ax.minorticks_off()
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("logements étiquetés pour entraîner le Random Forest")
    ax.set_ylabel("F1 sur les autres logements")
    ax.set_title("Combien d'étiquettes faut-il ?")
    _grille(ax)
    fig.tight_layout()
    return _sauver(fig, dossier, "apprentissage.png")


def prevision(tableau, dossier) -> Path:
    tableau = tableau.sort_values("mae", ascending=False)
    naifs = ["Veille (J-1)", "Même jour, semaine d'avant (J-7)", "Moyenne des 7 derniers jours"]
    couleurs = [ORANGE if m in naifs else BLEU for m in tableau["modele"]]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    _barres_h(ax, list(tableau["modele"]), tableau["mae"].to_numpy(), couleurs, dedans=True)
    reference = float(tableau.loc[tableau["modele"] == "Veille (J-1)", "mae"].iloc[0])
    ax.axvline(reference, color=ENCRE_2, lw=1.5, ls=(0, (6, 4)))
    ax.text(
        reference + 0.03, len(tableau) - 0.6, f"J-1 = {reference:.2f}", fontsize=9, color=ENCRE_2
    )
    ax.set_xlabel("erreur absolue moyenne (kWh par jour), plus bas = mieux")
    ax.set_title("Prévoir la consommation du lendemain")
    ax.scatter([], [], marker="s", s=60, color=ORANGE, label="référence naïve")
    ax.scatter([], [], marker="s", s=60, color=BLEU, label="modèle appris")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _sauver(fig, dossier, "prevision.png")


def generation(exemples: dict, groupe: str, saison: str, dossier, n_courbes: int = 25) -> Path:
    rng = np.random.default_rng(0)
    series = [
        ("reel", "Vraies journées", BLEU),
        ("profil_moyen", "Profil moyen + bruit", ORANGE),
        ("acp_gmm", "ACP + mélange gaussien", VERT),
    ]
    fig = plt.figure(figsize=(11, 6.4))
    grille = fig.add_gridspec(2, 3, height_ratios=[1, 0.9], hspace=0.45)
    heures = np.arange(48) / 2
    haut = max(np.nanpercentile(exemples[(groupe, saison, cle)], 99.5) for cle, _, _ in series)
    for k, (cle, titre, couleur) in enumerate(series):
        ax = fig.add_subplot(grille[0, k])
        jours = exemples[(groupe, saison, cle)]
        for j in jours[rng.choice(len(jours), n_courbes, replace=False)]:
            ax.plot(heures, j * 2, color=couleur, lw=0.8, alpha=0.45)
        ax.set_ylim(0, haut * 2)
        ax.set_xticks([0, 6, 12, 18, 24], ["0 h", "6 h", "12 h", "18 h", "24 h"])
        ax.set_title(titre, fontsize=10)
        if k == 0:
            ax.set_ylabel("kW")
        _grille(ax)
    bas = fig.add_subplot(grille[1, :])
    totaux = {cle: exemples[(groupe, saison, cle)].sum(axis=1) for cle, _, _ in series}
    bornes = np.linspace(0, np.percentile(totaux["reel"], 99.5), 60)
    for cle, titre, couleur in series:
        bas.hist(
            totaux[cle],
            bins=bornes,
            histtype="step",
            lw=2,
            color=couleur,
            label=titre,
            density=True,
        )
    bas.set_xlabel("consommation totale de la journée (kWh)")
    bas.set_yticks([])
    bas.spines["left"].set_visible(False)
    bas.set_title("Répartition des totaux journaliers")
    bas.legend()
    libelle = {"hiver": "en hiver", "ete": "en été"}[saison]
    fig.suptitle(
        f"Journées générées pour les {groupe} {libelle}",
        x=0.06,
        ha="left",
        fontweight="bold",
        fontsize=12,
    )
    return _sauver(fig, dossier, f"generation_{groupe.lower()}_{saison}.png")
