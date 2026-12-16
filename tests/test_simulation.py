import numpy as np

from rsrp import simulation


def test_forme_et_verite(sim):
    n, d, s = sim.courbes.kwh.shape
    assert (n, d, s) == (120, simulation.N_JOURS, 48)
    assert (sim.courbes.kwh >= 0).all()
    assert (sim.verite["type"] == "RS").sum() == round(120 * 0.08)
    assert sim.verite["id"].is_unique


def test_rs_moins_occupees(sim):
    occupation = sim.verite.groupby("type")["taux_occupation"].mean()
    assert occupation["RS"] < occupation["RP"]


def test_reproductible():
    a = simulation.simuler(n_clients=10, graine=7)
    b = simulation.simuler(n_clients=10, graine=7)
    assert np.array_equal(a.courbes.kwh, b.courbes.kwh)
