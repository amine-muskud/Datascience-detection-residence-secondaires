import numpy as np
import pandas as pd
import pytest

from rsrp import simulation
from rsrp.donnees import Courbes


@pytest.fixture(scope="session")
def sim():
    return simulation.simuler(n_clients=120, graine=3)


@pytest.fixture
def jouet():
    jours = pd.date_range("2024-01-01", periods=10, freq="D")
    profil = np.r_[np.full(12, 0.05), np.full(36, 0.3)]
    kwh = np.tile(profil, (2, 10, 1))
    kwh[0, 2:5] = 0.0
    kwh[1, 6] = 0.01
    kwh[1, 3, 10] = np.nan
    return Courbes(np.array([11, 22]), jours, kwh)
