import io

import numpy as np
import pytest

from rsrp import donnees

ENEDIS = """ID;horodate;valeur
42;2023-11-01 00:00:00+01:00;1000
42;2023-11-01 00:30:00+01:00;2000
43;2023-11-01 00:00:00+01:00;500
"""


def test_lecture_format_enedis():
    courbes = donnees.charger(io.StringIO(ENEDIS))
    assert courbes.ids.tolist() == [42, 43]
    assert str(courbes.jours[0].date()) == "2023-11-01"
    assert courbes.kwh[0, 0, 0] == pytest.approx(0.5)
    assert courbes.kwh[0, 0, 1] == pytest.approx(1.0)
    assert np.isnan(courbes.kwh[1, 0, 1])


def test_colonne_manquante():
    with pytest.raises(ValueError):
        donnees.lire_csv(io.StringIO("id,date,valeur\n1,2024-01-01,3\n"))


def test_aller_retour_csv(sim, tmp_path):
    petit = sim.courbes.selection(np.arange(3))
    chemin = donnees.ecrire_csv(petit, tmp_path / "courbes.csv")
    relu = donnees.charger(chemin, fuseau=None)
    assert relu.ids.tolist() == petit.ids.tolist()
    assert relu.kwh.shape == petit.kwh.shape
    assert np.allclose(relu.kwh, petit.kwh, atol=1e-4)


def test_journalier_garde_les_jours_absents(jouet):
    jouet.kwh[0, 9] = np.nan
    journalier = jouet.journalier()
    assert np.isnan(journalier[0, 9])
    assert journalier[0, 0] == pytest.approx(12 * 0.05 + 36 * 0.3)
