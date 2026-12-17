import numpy as np
import pytest

from rsrp import detection
from rsrp.variables import variables_activite, variables_occupation


def test_scores():
    s = detection.scores([1, 1, 0, 0], [1, 0, 1, 0], [0.9, 0.2, 0.6, 0.1])
    assert s["precision"] == pytest.approx(0.5)
    assert s["rappel"] == pytest.approx(0.5)
    assert (s["vp"], s["fp"], s["fn"], s["vn"]) == (1, 1, 1, 1)
    assert "pr_auc" in s


def test_methodes_sur_simulation(sim):
    activite = variables_activite(sim.courbes)
    occupation = variables_occupation(sim.courbes)
    y = (sim.verite["type"] == "RS").astype(int).to_numpy()
    rs = detection.kmeans_occupation(occupation)
    assert set(np.unique(rs)) <= {0, 1}
    vides = occupation["part_jours_vides"].to_numpy()
    assert vides[rs == 1].mean() > vides[rs == 0].mean()
    tableau = detection.comparer_methodes(activite, occupation, y)
    assert len(tableau) == 4 + 6
    assert tableau["f1"].between(0, 1).all()


def test_circularite(sim):
    activite = variables_activite(sim.courbes)
    etiquettes = detection.kmeans_activite(activite)
    tableau = detection.circularite(activite, etiquettes).set_index("modele")
    assert tableau.loc["Arbre à une seule question", "f1"] > 0.8


def test_stabilite(sim):
    activite = variables_activite(sim.courbes)
    frequence, tailles = detection.stabilite_bootstrap(activite, n=5)
    assert frequence.shape == (len(activite),)
    assert ((frequence >= 0) & (frequence <= 1)).all()
    assert len(tailles) == 5
