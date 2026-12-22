"""Launch Carbo or run a regression experiment from the terminal."""

import argparse
import sys


def train(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from training import DATASETS, MODEL_NAMES, run_experiment

    if args.dataset not in DATASETS:
        parser.error(f"choose a dataset from {', '.join(DATASETS)}")
    if args.model and args.model not in MODEL_NAMES:
        parser.error(f"choose a model from {', '.join(MODEL_NAMES)}")
    if not 0.1 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.1 and 0.5")
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")

    models = (args.model,) if args.model else MODEL_NAMES
    experiment = run_experiment(args.dataset, models, args.test_size, args.seed)
    print(DATASETS[args.dataset].name)
    print(
        f"Train: {experiment.train_size} | Test: {experiment.test_size} | "
        f"Excluded: {experiment.removed_rows}"
    )
    print(f"{'Model':<25} {'MAE':>14} {'RMSE':>14} {'R²':>10}")
    for result in experiment.results:
        print(
            f"{result.name:<25} {result.mae:>14,.2f} "
            f"{result.rmse:>14,.2f} {result.r2:>10.4f}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    cli = commands.add_parser("train", help="Train and evaluate regression models")
    cli.add_argument("--dataset", default="production", help="CSV filename stem")
    cli.add_argument("--model", help="Regressor name (default: compare all)")
    cli.add_argument("--test-size", type=float, default=0.2)
    cli.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.command == "train":
        return train(args, cli)

    from app import launch

    return launch()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ModuleNotFoundError as error:
        if error.name not in {"numpy", "pandas", "sklearn", "PySide6"}:
            raise
        print(
            f"Missing package: {error.name}. Install requirements with "
            "python -m pip install -r requirements.txt.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
