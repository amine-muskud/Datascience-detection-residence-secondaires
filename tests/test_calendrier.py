import pandas as pd

from rsrp import calendrier


def test_feries_connus():
    jours = pd.to_datetime(["2023-12-25", "2024-07-14", "2024-07-15"])
    assert calendrier.feries(jours).tolist() == [True, True, False]


def test_vacances_par_zone():
    jour = pd.to_datetime(["2024-03-01"])
    assert calendrier.vacances(jour, "A").tolist() == [True]
    assert calendrier.vacances(jour, "C").tolist() == [False]
    assert calendrier.vacances(pd.to_datetime(["2024-09-02"]), "ABC").tolist() == [False]


def test_saisons_et_weekend():
    jours = pd.to_datetime(["2024-01-15", "2024-04-15", "2024-07-15", "2024-10-15"])
    assert calendrier.saison(jours).tolist() == ["hiver", "printemps", "ete", "automne"]
    assert calendrier.weekend(pd.to_datetime(["2024-07-13", "2024-07-15"])).tolist() == [
        True,
        False,
    ]
