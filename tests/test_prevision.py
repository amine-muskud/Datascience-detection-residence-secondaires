import numpy as np
import pytest

from rsrp import prevision


@pytest.fixture(scope="module")
def jeu(sim):
    return prevision.jeu_prevision(sim.courbes.selection(np.arange(20)))


def test_retards(jeu, sim):
    client = jeu[jeu["id"] == sim.courbes.ids[0]].reset_index(drop=True)
    assert client.loc[1, "lag_1"] == pytest.approx(client.loc[0, "cible"])
    assert client.loc[7, "lag_7"] == pytest.approx(client.loc[0, "cible"])


def test_decoupage_chronologique(jeu):
    train, test = prevision.decoupage_chronologique(jeu, 0.2)
    assert train["date"].max() < test["date"].min()
    assert len(test) == pytest.approx(0.2 * len(jeu), rel=0.05)


def test_evaluer(jeu):
    tableau, _ = prevision.evaluer(jeu)
    tableau = tableau.set_index("modele")
    assert len(tableau) == 6
    assert tableau.loc["Veille (J-1)", "gain_vs_veille"] == 0
    assert tableau["mae"].gt(0).all()
