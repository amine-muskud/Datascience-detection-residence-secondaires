import numpy as np

from rsrp import injection
from rsrp.variables import variables_activite


def test_banc(sim):
    banc = injection.construire(sim.courbes, graine=0)
    reserve = variables_activite(sim.courbes)["active_day_rate"].to_numpy() >= 1
    assert len(banc.verite) == reserve.sum()
    n_rs = (banc.verite["type"] == "RS").sum()
    assert n_rs == round(reserve.sum() * 0.08)
    origine = sim.courbes.kwh[reserve]
    inchange = (banc.verite["profil"] == "inchangee").to_numpy()
    assert np.array_equal(banc.courbes.kwh[inchange], origine[inchange])
    rs = (banc.verite["type"] == "RS").to_numpy()
    assert not np.allclose(banc.courbes.kwh[rs], origine[rs])
    assert (banc.courbes.kwh >= 0).all()


def test_absence_garde_le_talon(sim):
    rng = np.random.default_rng(0)
    classiques = (sim.verite["type"] == "RP") & (sim.verite["profil"] == "classique")
    kwh = sim.courbes.kwh[int(np.flatnonzero(classiques)[0])]
    occ = np.ones(len(sim.courbes.jours))
    occ[100:150] = 0
    veille = injection.transformer(kwh, sim.courbes.jours, occ, "veille", rng)
    coupure = injection.transformer(kwh, sim.courbes.jours, occ, "coupure", rng)
    assert (coupure[101:149] == 0).all()
    assert veille[101:149].sum() > 0
    assert veille[101:149].sum() < kwh[101:149].sum()
    assert np.array_equal(veille[:99], kwh[:99])
