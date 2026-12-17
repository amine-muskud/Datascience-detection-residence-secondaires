import numpy as np
import pytest

from rsrp import variables


def test_series():
    assert variables.plus_longue_serie(np.array([1, 1, 0, 1, 1, 1, 0], bool)) == 3
    assert variables.nb_debuts(np.array([1, 0, 0, 1, 1, 0, 1], bool)) == 3
    assert variables.nb_debuts(np.array([], bool)) == 0


def test_variables_activite(jouet):
    v = variables.variables_activite(jouet).set_index("id")
    assert v.loc[11, "active_day_rate"] == pytest.approx(0.7)
    assert v.loc[11, "max_gap_days"] == 3
    assert v.loc[11, "n_periodes"] == 2
    assert v.loc[22, "active_day_rate"] == 1.0


def test_jours_vides_detecte_le_talon(jouet):
    vides = variables.jours_vides(jouet)
    assert vides[0, 2:5].all() and not vides[0, 0]
    assert vides[1, 6] and vides[1].sum() == 1


def test_variables_occupation(jouet):
    v = variables.variables_occupation(jouet).set_index("id")
    assert v.loc[11, "part_jours_vides"] == pytest.approx(0.3)
    assert v.loc[11, "plus_longue_absence"] == 3
    assert list(v.columns) == variables.VARIABLES_OCCUPATION
