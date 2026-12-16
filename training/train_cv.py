"""Stratified 5-fold cross-validation pipeline for ARM-Net on ALL-IDB1, ALL-IDB2, and COMBINED.

Evaluation protocol:
    - Outer 5-fold stratified split separates outer_train and outer_test.
    - Inner stratified split separates inner_train and inner_val (used for early stopping/LR).
    - Standard Batch Normalization is used throughout: BN moving statistics update
      naturally during training (training=True) and are frozen during validation and
      testing (training=False).
    - The best checkpoint selected by val_loss is saved with all BN statistics intact,
      reloaded directly, and evaluated on the untouched outer test fold.
    - Outer test data is never used for training, augmentation, or model selection.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split

import config as config
from pipeline.dataset_config import expand_dataset_modes, get_dataset_spec
from pipeline.dataset_loader import create_tf_dataset, load_dataset_arrays
from training.evaluate import (
    evaluate_model,
    load_best_model,
    measure_batch1_latency,
    save_confusion_matrix_csv,
)
from training.train import (
    compile_arm_net,
    make_callbacks,
    prepare_training_dataset,
    train_final_model,
)

METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "sensitivity",
    "specificity",
    "f1",
    "macro_f1",
    "balanced_accuracy",
    "best_epoch",
    "best_val_loss",
    "parameters",
    "training_seconds",
    "inference_ms_batch1",
]


def _write_experiment_config(
    out_dir,
    dataset_mode: str,
    n_samples: int,
    n_splits: int,
    seeds: List[int],
    batch_size: int,
    epochs: int,
    learning_rate: float,
) -> None:
    cfg_row = {
        "dataset_mode": dataset_mode,
        "num_samples": n_samples,
        "input_height": config.IMG_HEIGHT,
        "input_width": config.IMG_WIDTH,
        "channels": config.NUM_CHANNELS,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_epochs": epochs,
        "n_splits": n_splits,
        "fold_seed": config.FOLD_SEED,
        "model_seeds": ",".join(str(s) for s in seeds),
        "inner_val_size": config.INNER_VAL_SIZE,
        "dropout_rate": config.DROPOUT_RATE,
        "optimizer": "Adam",
        "loss": "SparseCategoricalCrossentropy",
        "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
        "reduce_lr_patience": config.REDUCE_LR_PATIENCE,
        "reduce_lr_factor": config.REDUCE_LR_FACTOR,
        "evaluation_checkpoint_policy": "best_val_loss_checkpoint_standard_bn",
        "negative_class": "0:Normal",
        "positive_class": "1:ALL",
    }
    pd.DataFrame([cfg_row]).to_csv(out_dir / "experiment_config.csv", index=False)


def _write_aggregate_reports(out_dir, results_df: pd.DataFrame) -> None:
    # 1. aggregate_mean_std.csv (across all runs)
    results_df[METRIC_COLUMNS].agg(["mean", "std"]).T.to_csv(
        out_dir / "aggregate_mean_std.csv"
    )

    # 2. fold_metrics.csv (fold-level mean and std across seeds)
    fold_groups = results_df.groupby("fold", as_index=False)
    fold_rows = []
    for fold_num, group in fold_groups:
        row: Dict[str, object] = {
            "fold": int(fold_num),
            "n_seeds": int(len(group)),
            "aggregation_method": "mean_and_std_across_seeds_within_fold",
        }
        for col in METRIC_COLUMNS + ["tn", "fp", "fn", "tp"]:
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_std"] = float(group[col].std(ddof=1)) if len(group) > 1 else 0.0
        fold_rows.append(row)
    pd.DataFrame(fold_rows).to_csv(out_dir / "fold_metrics.csv", index=False)

    # 3. summary_metrics.csv (overall mean & std across runs AND across fold means)
    summary_rows = []
    for col in METRIC_COLUMNS:
        summary_rows.append(
            {
                "metric": col,
                "run_level_mean": float(results_df[col].mean()),
                "run_level_std": float(results_df[col].std(ddof=1)) if len(results_df) > 1 else 0.0,
                "n_runs": int(len(results_df)),
                "fold_level_mean": float(
                    pd.DataFrame(fold_rows)[f"{col}_mean"].mean()
                ),
                "fold_level_std": float(
                    pd.DataFrame(fold_rows)[f"{col}_mean"].std(ddof=1)
                )
                if len(fold_rows) > 1
                else 0.0,
                "n_folds": int(len(fold_rows)),
                "aggregation_methodology": (
                    "run_level: across all (fold, seed) runs; "
                    "fold_level: mean of per-fold seed-averaged metrics"
                ),
            }
        )
    pd.DataFrame(summary_rows).to_csv(out_dir / "summary_metrics.csv", index=False)

    # 4. aggregate_confusion_matrix.csv (averaged per-run counts; never mislabeled as unique samples)
    cm_df = results_df[["tn", "fp", "fn", "tp"]]
    agg_cm_rows = [
        {
            "statistic": "mean_per_run",
            "tn_normal_as_normal": float(cm_df["tn"].mean()),
            "fp_normal_as_all": float(cm_df["fp"].mean()),
            "fn_all_as_normal": float(cm_df["fn"].mean()),
            "tp_all_as_all": float(cm_df["tp"].mean()),
            "n_runs": int(len(results_df)),
            "note": "Mean confusion counts across (fold, seed) runs; not unique sample counts.",
        },
        {
            "statistic": "std_per_run",
            "tn_normal_as_normal": float(cm_df["tn"].std(ddof=1)) if len(cm_df) > 1 else 0.0,
            "fp_normal_as_all": float(cm_df["fp"].std(ddof=1)) if len(cm_df) > 1 else 0.0,
            "fn_all_as_normal": float(cm_df["fn"].std(ddof=1)) if len(cm_df) > 1 else 0.0,
            "tp_all_as_all": float(cm_df["tp"].std(ddof=1)) if len(cm_df) > 1 else 0.0,
            "n_runs": int(len(results_df)),
            "note": "Sample standard deviation across (fold, seed) runs.",
        },
    ]
    pd.DataFrame(agg_cm_rows).to_csv(
        out_dir / "aggregate_confusion_matrix.csv", index=False
    )


def run_cv_for_dataset(
    dataset_mode: str,
    n_splits: int = config.N_SPLITS,
    seeds: Optional[List[int]] = None,
    batch_size: int = config.BATCH_SIZE,
    epochs: int = config.EPOCHS,
    learning_rate: float = config.LEARNING_RATE,
    max_folds: Optional[int] = None,
    max_seeds: Optional[int] = None,
    train_final: bool = False,
) -> pd.DataFrame:
    """Run stratified k-fold cross-validation for one dataset mode."""
    spec = get_dataset_spec(dataset_mode)
    out_dir = spec.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)
    (out_dir / "histories").mkdir(exist_ok=True)
    (out_dir / "confusion_matrices").mkdir(exist_ok=True)

    active_seeds = list(seeds) if seeds is not None else list(config.MODEL_SEEDS)
    if max_seeds is not None:
        active_seeds = active_seeds[:max_seeds]

    images, labels, manifest = load_dataset_arrays(spec.name)

    _write_experiment_config(
        out_dir=out_dir,
        dataset_mode=spec.name,
        n_samples=len(images),
        n_splits=n_splits,
        seeds=active_seeds,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
    )

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=config.FOLD_SEED,
    )
    folds = list(splitter.split(images, labels))

    assignments = []
    for fold_number, (outer_train, outer_test) in enumerate(folds, start=1):
        for role, idxs in (("train", outer_train), ("test", outer_test)):
            for idx in idxs:
                assignments.append(
                    {
                        "index": int(idx),
                        "image_name": manifest.iloc[idx]["image_name"],
                        "dataset_source": manifest.iloc[idx]["dataset_source"],
                        "class_label": int(labels[idx]),
                        "fold": fold_number,
                        "role": role,
                    }
                )
    pd.DataFrame(assignments).to_csv(out_dir / "fold_assignments.csv", index=False)

    selected_folds = folds[:max_folds] if max_folds is not None else folds

    results: List[Dict[str, object]] = []
    prediction_rows: List[Dict[str, object]] = []

    for fold_number, (outer_train, outer_test) in enumerate(selected_folds, start=1):
        inner_train, inner_val = train_test_split(
            outer_train,
            test_size=config.INNER_VAL_SIZE,
            random_state=config.FOLD_SEED + fold_number,
            stratify=labels[outer_train],
        )

        for model_seed in active_seeds:
            run_seed = model_seed + fold_number * 10000
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(run_seed)

            train_ds = create_tf_dataset(
                images[inner_train],
                labels[inner_train],
                batch_size=batch_size,
                training=True,
                seed=run_seed,
            )
            train_ds = prepare_training_dataset(train_ds, batch_size=batch_size)
            val_ds = create_tf_dataset(
                images[inner_val],
                labels[inner_val],
                batch_size=batch_size,
                training=False,
                seed=run_seed,
            )

            run_name = f"fold_{fold_number}_seed_{model_seed}"
            checkpoint = out_dir / "models" / f"{run_name}.keras"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            if checkpoint.exists():
                checkpoint.unlink()
            history_file = out_dir / "histories" / f"{run_name}.csv"

            model = compile_arm_net(learning_rate=learning_rate)
            start = time.perf_counter()
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs,
                callbacks=make_callbacks(checkpoint, history_file),
                verbose=1,
            )
            training_seconds = time.perf_counter() - start

            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Expected checkpoint was not created for {run_name}: {checkpoint}"
                )

            val_losses = history.history.get("val_loss", [])
            if not val_losses:
                raise RuntimeError(
                    f"No val_loss recorded in training history for {run_name}."
                )
            best_idx = int(np.argmin(val_losses))
            best_epoch = best_idx + 1
            best_val_loss = float(val_losses[best_idx])

            x_outer_test = images[outer_test]
            y_outer_test = labels[outer_test]

            # Reload best val_loss checkpoint (with BN moving statistics intact)
            # and evaluate directly on the untouched outer test fold.
            original_best_model = load_best_model(checkpoint)
            metrics, probabilities, predictions = evaluate_model(
                original_best_model, x_outer_test, y_outer_test
            )

            save_confusion_matrix_csv(
                metrics["tn"],
                metrics["fp"],
                metrics["fn"],
                metrics["tp"],
                out_dir / "confusion_matrices" / f"{run_name}.csv",
            )

            for local_i, global_idx in enumerate(outer_test):
                prediction_rows.append(
                    {
                        "tensor_index": int(global_idx),
                        "image_name": manifest.iloc[global_idx]["image_name"],
                        "dataset_source": manifest.iloc[global_idx]["dataset_source"],
                        "fold": fold_number,
                        "seed": model_seed,
                        "true_label": int(y_outer_test[local_i]),
                        "predicted_label": int(predictions[local_i]),
                        "prob_normal": float(probabilities[local_i, 0]),
                        "prob_all": float(probabilities[local_i, 1]),
                    }
                )
            pd.DataFrame(prediction_rows).to_csv(
                out_dir / "prediction_details.csv", index=False
            )

            inference_ms = measure_batch1_latency(
                original_best_model, x_outer_test[:1]
            )

            results.append(
                {
                    "dataset_mode": spec.name,
                    "fold": fold_number,
                    "model_seed": model_seed,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "parameters": int(original_best_model.count_params()),
                    "training_seconds": training_seconds,
                    "inference_ms_batch1": inference_ms,
                    **metrics,
                }
            )
            results_df = pd.DataFrame(results)
            results_df.to_csv(out_dir / "run_metrics.csv", index=False)
            print(f"\n[{spec.name}] Completed {run_name}: {metrics}")

    results_df = pd.DataFrame(results)
    if not results_df.empty:
        _write_aggregate_reports(out_dir, results_df)

    if train_final:
        train_final_model(
            dataset_mode=spec.name,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
        )

    print(f"\n[{spec.name}] Cross-validation complete. Outputs saved to: {out_dir}")
    return results_df


def run_cv_all(
    dataset_mode: str = "all",
    **kwargs,
) -> Dict[str, pd.DataFrame]:
    """Run cross-validation for one or all dataset modes."""
    modes = expand_dataset_modes(dataset_mode, include_combined=True)
    return {mode: run_cv_for_dataset(mode, **kwargs) for mode in modes}


if __name__ == "__main__":
    run_cv_all("all")
