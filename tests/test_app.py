from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_tableau_de_bord_sur_simulation():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.sidebar.radio[0].set_value("Courbes simulées").run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert any(m.label == "Logements" for m in at.metric)
