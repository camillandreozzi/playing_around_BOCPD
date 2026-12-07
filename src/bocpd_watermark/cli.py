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
    args = parser.parse_args()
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
