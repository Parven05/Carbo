"""Command-line entry point for reproducible learning experiments."""

import argparse

from scripts.training import MODEL_NAMES, STAGES, run_experiment


def main(default_stage: str | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=STAGES, default=default_stage or "A1"
    )
    parser.add_argument("--model", choices=MODEL_NAMES, action="append")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.1 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.1 and 0.5")
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")

    experiment = run_experiment(
        args.stage, tuple(args.model or MODEL_NAMES), args.test_size, args.seed
    )
    print(f"{args.stage} - {STAGES[args.stage].name}")
    print(
        f"Train: {experiment.train_size} | Test: {experiment.test_size} | "
        f"Excluded rows: {experiment.removed_rows}"
    )
    print(f"{'Model':<25} {'MAE':>14} {'RMSE':>14} {'R2':>10}")
    for result in experiment.results:
        print(
            f"{result.name:<25} {result.mae:>14,.2f} "
            f"{result.rmse:>14,.2f} {result.r2:>10.4f}"
        )


if __name__ == "__main__":
    main()
