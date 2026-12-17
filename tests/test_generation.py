import numpy as np

from rsrp import generation


def _jours(sim):
    rp = (sim.verite["type"] == "RP").to_numpy()
    jours = generation.jours_du_groupe(sim.courbes, rp, "hiver")
    return jours[np.random.default_rng(0).permutation(len(jours))]


def test_generateurs(sim):
    reels = _jours(sim)[:2000]
    for gen in (generation.GenerateurProfilMoyen(), generation.GenerateurMelange(max_melange=3)):
        faux = gen.fit(reels).sample(300, graine=1)
        assert faux.shape == (300, 48)
        assert (faux >= 0).all()


def test_comparer(sim):
    reels = _jours(sim)[:2000]
    metriques = generation.comparer(reels[:1000], reels[1000:])
    assert metriques["auc_discriminateur"] < 0.65
    faux = generation.GenerateurProfilMoyen().fit(reels).sample(1000)
    assert generation.comparer(reels[:1000], faux)["auc_discriminateur"] > 0.8
    assert set(metriques) >= {"mae_profil_moyen", "wasserstein_total_jour"}
    assert np.isfinite(list(metriques.values())).all()
