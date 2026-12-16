from rsrp.__main__ import main


def test_analyse_complete_sur_simulation(tmp_path):
    sortie, images = tmp_path / "reports", tmp_path / "img"
    main(
        [
            "analyser",
            "--simulation",
            "--clients",
            "120",
            "--rapide",
            "--sortie",
            str(sortie),
            "--figures",
            str(images),
        ]
    )
    rapport = (sortie / "resultats.md").read_text(encoding="utf-8")
    assert "Banc d'essai" in rapport and "Prévision" in rapport
    assert (sortie / "resultats.json").exists()
    assert (sortie / "rs_probables.csv").exists()
    assert len(list(images.glob("*.png"))) >= 7


def test_simuler(tmp_path):
    main(["simuler", "--clients", "5", "--sortie", str(tmp_path / "sim.csv")])
    assert (tmp_path / "sim.csv").exists()
    assert (tmp_path / "sim_verite.csv").exists()
