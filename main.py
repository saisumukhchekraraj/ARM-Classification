"""Main CLI entry point for the ARM-Classification pipeline."""

from __future__ import annotations

import argparse
from typing import List

import config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ARM-Classification: ALL-IDB1, ALL-IDB2, and COMBINED training pipeline."
    )
    parser.add_argument(
        "command",
        choices=["inspect", "preprocess", "train", "all"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["idb1", "idb2", "combined", "all"],
        help="Target dataset mode (default: all).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help=f"Training batch size (default: {config.BATCH_SIZE}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.EPOCHS,
        help=f"Maximum training epochs per run (default: {config.EPOCHS}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=config.LEARNING_RATE,
        help=f"Adam learning rate (default: {config.LEARNING_RATE}).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=config.N_SPLITS,
        help=f"Number of stratified CV folds (default: {config.N_SPLITS}).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(config.MODEL_SEEDS),
        help=f"Model random seeds (default: {config.MODEL_SEEDS}).",
    )
    parser.add_argument(
        "--max-folds",
        type=int,
        default=None,
        help="Optional cap on number of folds to execute.",
    )
    parser.add_argument(
        "--max-seeds",
        type=int,
        default=None,
        help="Optional cap on number of seeds to execute.",
    )
    parser.add_argument(
        "--train-final",
        action="store_true",
        help="Also train a final model on all available training data after CV.",
    )
    parser.add_argument(
        "--cross-dataset",
        action="store_true",
        help="Also run cross-dataset evaluation (ALL_IDB1 -> ALL_IDB2 and ALL_IDB2 -> ALL_IDB1).",
    )
    return parser


def _run_inspect(dataset: str) -> None:
    from pipeline.data_inspection import inspect_all

    if dataset == "combined":
        print("[inspect] Inspecting raw ALL_IDB1 and ALL_IDB2 for combined mode...")
        inspect_all("all")
    else:
        inspect_all(dataset)


def _run_preprocess(dataset: str) -> None:
    from pipeline.dataset_pipeline import preprocess_dataset

    preprocess_dataset(dataset_mode=dataset, run_inspection_if_missing=True)


def _run_train(args: argparse.Namespace) -> None:
    from training.evaluate import run_cross_dataset_evaluation
    from training.train_cv import run_cv_all

    run_cv_all(
        dataset_mode=args.dataset,
        n_splits=args.folds,
        seeds=args.seeds,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        max_folds=args.max_folds,
        max_seeds=args.max_seeds,
        train_final=args.train_final,
    )

    if args.cross_dataset:
        for train_mode, test_mode in (("ALL_IDB1", "ALL_IDB2"), ("ALL_IDB2", "ALL_IDB1")):
            run_cross_dataset_evaluation(
                train_mode=train_mode,
                test_mode=test_mode,
                batch_size=args.batch_size,
                epochs=args.epochs,
                learning_rate=args.lr,
            )


def main(argv: List[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        _run_inspect(args.dataset)
    elif args.command == "preprocess":
        _run_preprocess(args.dataset)
    elif args.command == "train":
        _run_train(args)
    elif args.command == "all":
        _run_inspect(args.dataset)
        _run_preprocess(args.dataset)
        _run_train(args)


if __name__ == "__main__":
    main()
