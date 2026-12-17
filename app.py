from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from rsrp import detection, donnees, simulation
from rsrp.telechargement import NOM_CSV
from rsrp.variables import jours_vides, variables_activite, variables_occupation

RACINE = Path(__file__).parent
CHEMIN_ENEDIS = RACINE / "data" / NOM_CSV
RAPPORT = RACINE / "reports" / "resultats.md"
LISTE = RACINE / "reports" / "rs_probables.csv"
FIGURES = RACINE / "docs" / "img"
BLEU, ORANGE, GRIS = "#257de0", "#f47230", "#c2c2c2"
ECHELLE = [[0, "#ffffff"], [0.2, "#cce3fd"], [0.45, "#84b9f3"], [0.7, "#338ced"], [1, "#0e3d7e"]]

SOURCE_ENEDIS = "Jeu Enedis RES2 6-9 kVA"
SOURCE_IMPORT = "Importer un CSV"
SOURCE_SIMULATION = "Courbes simulées"

st.set_page_config(page_title="Résidences secondaires et courbes Linky", layout="wide")


@st.cache_data(show_spinner="Lecture des courbes...")
def lire_fichier(chemin: str) -> donnees.Courbes:
    return donnees.charger(chemin)


@st.cache_data(show_spinner="Lecture des courbes...")
def lire_import(contenu: bytes) -> donnees.Courbes:
    return donnees.charger(io.BytesIO(contenu))


@st.cache_data(show_spinner="Simulation...")
def simuler(n: int, graine: int):
    sim = simulation.simuler(n_clients=n, graine=graine)
    return sim.courbes, sim.verite


@st.cache_data(show_spinner="Calcul des variables et des groupes...")
def analyser(_courbes: donnees.Courbes, cle: str) -> pd.DataFrame:
    activite = variables_activite(_courbes)
    occupation = variables_occupation(_courbes)
    tableau = activite.merge(occupation.drop(columns=["conso_moy_kWh", "delta_hiver_ete"]), on="id")
    tableau["kmeans_activite"] = detection.kmeans_activite(activite)
    tableau["kmeans_occupation"] = detection.kmeans_occupation(occupation)
    return tableau


def choisir_source():
    options = [SOURCE_IMPORT, SOURCE_SIMULATION]
    if CHEMIN_ENEDIS.exists():
        options.insert(0, SOURCE_ENEDIS)
    source = st.sidebar.radio("Courbes à analyser", options)
    verite = None
    if source == SOURCE_ENEDIS:
        courbes, cle = lire_fichier(str(CHEMIN_ENEDIS)), "enedis"
    elif source == SOURCE_IMPORT:
        fichier = st.sidebar.file_uploader("CSV avec les colonnes id, horodate, valeur (W)")
        if fichier is None:
            st.info(
                "Dépose un fichier CSV dans la barre de gauche, ou choisis les courbes simulées."
            )
            st.stop()
        contenu = fichier.getvalue()
        courbes, cle = lire_import(contenu), f"import-{hash(contenu)}"
    else:
        n = st.sidebar.slider("Nombre de logements", 50, 300, 120, step=10)
        graine = st.sidebar.number_input("Graine", 0, 999, 0)
        courbes, verite = simuler(n, int(graine))
        cle = f"simulation-{n}-{graine}"
    return source, courbes, cle, verite


def vue_ensemble(courbes: donnees.Courbes, tableau: pd.DataFrame) -> None:
    journalier = courbes.journalier()
    colonnes = st.columns(5)
    colonnes[0].metric("Logements", courbes.n_clients)
    colonnes[1].metric("Jours", len(courbes.jours))
    colonnes[2].metric("kWh par jour en moyenne", f"{np.nanmean(journalier):.1f}")
    colonnes[3].metric("RS selon K-Means activité", int(tableau["kmeans_activite"].sum()))
    colonnes[4].metric("RS selon K-Means occupation", int(tableau["kmeans_occupation"].sum()))
    serie = pd.DataFrame({"jour": courbes.jours, "kWh": np.nanmean(journalier, axis=0)})
    fig = px.line(serie, x="jour", y="kWh", title="Consommation moyenne d'un logement par jour")
    fig.update_traces(line_color=BLEU)
    st.plotly_chart(fig, width="stretch")


def un_logement(courbes: donnees.Courbes, tableau: pd.DataFrame) -> None:
    ordre = tableau.sort_values("part_jours_vides", ascending=False)["id"].tolist()
    ident = st.selectbox("Logement (triés du plus souvent vide au moins souvent vide)", ordre)
    i = int(np.where(courbes.ids == ident)[0][0])
    ligne = tableau.set_index("id").loc[ident]
    colonnes = st.columns(4)
    colonnes[0].metric("Jours vides", f"{ligne['part_jours_vides']:.0%}")
    colonnes[1].metric("Plus longue absence", f"{int(ligne['plus_longue_absence'])} j")
    colonnes[2].metric("K-Means activité", "RS" if ligne["kmeans_activite"] else "RP")
    colonnes[3].metric("K-Means occupation", "RS" if ligne["kmeans_occupation"] else "RP")
    carte = px.imshow(
        courbes.kwh[i] * 2,
        aspect="auto",
        color_continuous_scale=ECHELLE,
        labels={"x": "heure", "y": "jour", "color": "kW"},
        x=np.arange(48) / 2,
        y=courbes.jours.strftime("%Y-%m-%d"),
        title="Puissance moyenne par demi-heure (une ligne = un jour)",
    )
    st.plotly_chart(carte, width="stretch")
    vides = jours_vides(courbes.selection([i]))[0]
    jour = pd.DataFrame(
        {
            "jour": courbes.jours,
            "kWh": courbes.journalier()[i],
            "etat": np.where(vides, "jour vide", "jour occupé"),
        }
    )
    fig = px.bar(
        jour,
        x="jour",
        y="kWh",
        color="etat",
        title="Consommation jour par jour",
        color_discrete_map={"jour occupé": BLEU, "jour vide": ORANGE},
    )
    st.plotly_chart(fig, width="stretch")


def onglet_detection(tableau: pd.DataFrame, verite) -> None:
    vue = tableau.assign(
        groupe=np.select(
            [
                (tableau["kmeans_activite"] == 1) & (tableau["kmeans_occupation"] == 1),
                tableau["kmeans_occupation"] == 1,
                tableau["kmeans_activite"] == 1,
            ],
            ["RS pour les deux", "RS pour K-Means occupation", "RS pour K-Means activité"],
            "RP pour les deux",
        )
    )
    fig = px.scatter(
        vue,
        x="active_day_rate",
        y="part_jours_vides",
        color="groupe",
        hover_data=["id"],
        labels={
            "active_day_rate": "part de jours avec conso > 0",
            "part_jours_vides": "part de jours vides",
        },
        color_discrete_map={
            "RS pour les deux": ORANGE,
            "RS pour K-Means occupation": BLEU,
            "RS pour K-Means activité": "#00b894",
            "RP pour les deux": GRIS,
        },
    )
    st.plotly_chart(fig, width="stretch")
    if verite is not None:
        y = (verite.set_index("id").loc[tableau["id"], "type"] == "RS").astype(int).to_numpy()
        lignes = [
            {"méthode": nom, **detection.scores(y, tableau[col])}
            for nom, col in [
                ("K-Means activité", "kmeans_activite"),
                ("K-Means occupation", "kmeans_occupation"),
            ]
        ]
        st.subheader("Comparaison avec la vérité de la simulation")
        st.dataframe(pd.DataFrame(lignes).round(2), hide_index=True)
    candidats = vue[vue["groupe"] != "RP pour les deux"].sort_values(
        "part_jours_vides", ascending=False
    )
    st.subheader(f"{len(candidats)} logements classés RS par au moins une méthode")
    st.dataframe(candidats.round(3), hide_index=True)


def onglet_resultats() -> None:
    if LISTE.exists():
        st.subheader("Logements que plusieurs méthodes classent en RS (jeu Enedis)")
        st.dataframe(pd.read_csv(LISTE), hide_index=True)
    for image in sorted(FIGURES.glob("*.png")):
        st.image(str(image))
    if RAPPORT.exists():
        st.markdown(RAPPORT.read_text(encoding="utf-8"))
    else:
        st.info("Lance python -m rsrp analyser pour produire le rapport complet.")


def main() -> None:
    st.title("Résidences principales ou secondaires ?")
    st.caption("Analyse de courbes de charge Linky au pas de 30 minutes")
    source, courbes, cle, verite = choisir_source()
    tableau = analyser(courbes, cle)
    onglets = st.tabs(["Vue d'ensemble", "Un logement", "Détection", "Résultats du projet"])
    with onglets[0]:
        vue_ensemble(courbes, tableau)
    with onglets[1]:
        un_logement(courbes, tableau)
    with onglets[2]:
        onglet_detection(tableau, verite)
    with onglets[3]:
        onglet_resultats()


main()
