from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rsrp import donnees, evaluation, rapport, simulation, telechargement


def _courbes(args):
    if args.simulation:
        return simulation.simuler(n_clients=args.clients, graine=0).courbes, "courbes simulées"
    chemin = Path(args.csv)
    if not chemin.exists():
        sys.exit(f"{chemin} introuvable, lance d'abord : python -m rsrp telecharger")
    return donnees.charger(chemin), f"Enedis open data ({chemin.name})"


def commande_telecharger(args) -> None:
    print(f"source : {telechargement.PAGE}")
    chemin = telechargement.telecharger(args.dossier)
    print(f"courbes prêtes : {chemin}")


def commande_analyser(args) -> None:
    courbes, source = _courbes(args)
    print(f"{courbes.n_clients} logements, {len(courbes.jours)} jours ({source})")
    graines = range(2) if args.rapide else evaluation.GRAINES
    resultats = evaluation.tout(
        courbes, graines=graines, n_bootstrap=30 if args.rapide else 200, rapide=args.rapide
    )
    for chemin in rapport.ecrire(resultats, args.sortie, source):
        print(f"écrit : {chemin}")
    if not args.sans_figures:
        for chemin in rapport.figures_toutes(resultats, courbes, args.figures):
            print(f"figure : {chemin}")


def commande_simuler(args) -> None:
    sim = simulation.simuler(n_clients=args.clients, part_rs=args.part_rs, graine=args.graine)
    chemin = donnees.ecrire_csv(sim.courbes, args.sortie)
    verite = Path(args.sortie).with_name(Path(args.sortie).stem + "_verite.csv")
    sim.verite.to_csv(verite, index=False)
    print(f"écrit : {chemin} et {verite}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m rsrp")
    sous = parser.add_subparsers(dest="commande", required=True)

    p = sous.add_parser("telecharger", help="récupère le jeu RES2 6-9 kVA sur l'open data Enedis")
    p.add_argument("--dossier", default="data")
    p.set_defaults(fonction=commande_telecharger)

    p = sous.add_parser("analyser", help="lance toutes les évaluations et écrit le rapport")
    p.add_argument("--csv", default=f"data/{telechargement.NOM_CSV}")
    p.add_argument("--simulation", action="store_true", help="travaille sur des courbes simulées")
    p.add_argument("--clients", type=int, default=200)
    p.add_argument("--sortie", default="reports")
    p.add_argument("--figures", default="docs/img")
    p.add_argument("--rapide", action="store_true")
    p.add_argument("--sans-figures", action="store_true")
    p.set_defaults(fonction=commande_analyser)

    p = sous.add_parser("simuler", help="écrit un CSV de courbes simulées avec leur vérité")
    p.add_argument("--clients", type=int, default=200)
    p.add_argument("--part-rs", type=float, default=0.08)
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--sortie", default="data/simulation.csv")
    p.set_defaults(fonction=commande_simuler)

    args = parser.parse_args(argv)
    args.fonction(args)


if __name__ == "__main__":
    main()
