import argparse
import json
from pathlib import Path

from .benchmark import run_benchmark


def main():
    parser = argparse.ArgumentParser(description="Simulated soft red–green watermark localization")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a configured benchmark and generate figures")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--replicates", type=int)
    plot = sub.add_parser("plot", help="regenerate figures from saved results")
    plot.add_argument("--output", type=Path, required=True)
    study = sub.add_parser("hazard-study", help="calibrate and validate online duration families")
    study.add_argument("--config", type=Path, required=True)
    study.add_argument("--output", type=Path, required=True)
    decision = sub.add_parser("decision-study", help="compare posterior decision rules on cached posteriors")
    decision.add_argument("--config", type=Path, required=True)
    decision.add_argument("--output", type=Path, required=True)
    checks = sub.add_parser("decision-checks", help="exhaustive, Monte Carlo and runtime checks of the decision rules")
    checks.add_argument("--config", type=Path, required=True)
    checks.add_argument("--output", type=Path, required=True)
    decision_plot = sub.add_parser("decision-plot", help="regenerate decision-study figures")
    decision_plot.add_argument("--output", type=Path, required=True)
    decision_plot.add_argument("--reanalyse", action="store_true",
                               help="rebuild tables from the saved per-document results first")
    args = parser.parse_args()
    if args.command in ("decision-study", "decision-checks", "decision-plot"):
        from .decision_plots import make_check_figures, make_decision_figures
        if args.command == "decision-study":
            from .decision_study import run_decision_study
            run_decision_study(json.loads(args.config.read_text()), args.output)
        elif args.command == "decision-checks":
            from .decision_checks import run_checks
            run_checks(json.loads(args.config.read_text()), args.output)
            print(f"Figures: {make_check_figures(args.output)}")
            return
        if args.command == "decision-plot" and args.reanalyse:
            from .decision_analysis import analyse
            analyse(args.output, json.loads((args.output / "metadata.json").read_text())["spec"])
        if (args.output / "exhaustive_summary.csv").exists():
            print(f"Figures: {make_check_figures(args.output)}")
        else:
            print(f"Figures: {make_decision_figures(args.output)}")
        return
    if args.command == "hazard-study":
        from .hazard_study import run_hazard_study
        run_hazard_study(json.loads(args.config.read_text()), args.output)
        return
    if args.command == "run":
        spec = json.loads(args.config.read_text())
        if args.replicates is not None:
            spec["replicates"] = args.replicates
        run_benchmark(spec, args.output)
    from .plotting import make_figures
    directory = make_figures(args.output)
    print(f"Figures: {directory}\nNumerical summary: {args.output / 'summary.txt'}")


if __name__ == "__main__":
    main()
