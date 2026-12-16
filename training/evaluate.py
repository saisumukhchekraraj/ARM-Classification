"""Evaluation metrics, confusion matrix helpers, and optional cross-dataset evaluation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

import config
from models.sab import ChannelAveragePooling, ChannelMaxPooling
from pipeline.dataset_config import get_dataset_spec
from pipeline.dataset_loader import create_tf_dataset, load_dataset_arrays
from training.train import compile_arm_net, make_callbacks, prepare_training_dataset


def load_best_model(checkpoint_path: str | Path) -> tf.keras.Model:
    """Load a saved ARM-Net checkpoint with custom SAB pooling layers."""
    return tf.keras.models.load_model(
        str(checkpoint_path),
        custom_objects={
            "ChannelAveragePooling": ChannelAveragePooling,
            "ChannelMaxPooling": ChannelMaxPooling,
        },
    )


def compute_classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> Dict[str, float | int]:
    """Compute binary classification metrics with fixed label order [0=Normal, 1=ALL]."""
    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=config.LABEL_ORDER,
    ).ravel()

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_model(
    model: tf.keras.Model,
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = config.EVAL_BATCH_SIZE,
) -> Tuple[Dict[str, float | int], np.ndarray, np.ndarray]:
    """Run inference and return (metrics, probabilities, predicted_labels)."""
    probabilities = model.predict(images, batch_size=batch_size, verbose=0)
    predictions = np.argmax(probabilities, axis=1).astype(np.int32)
    metrics = compute_classification_metrics(labels, predictions)
    return metrics, probabilities, predictions


def measure_batch1_latency(
    model: tf.keras.Model,
    sample_image: np.ndarray,
    warmup_runs: int = 5,
    timed_runs: int = 30,
) -> float:
    """Measure mean single-image inference latency in milliseconds."""
    sample = tf.convert_to_tensor(sample_image, dtype=tf.float32)
    for _ in range(warmup_runs):
        _ = model(sample, training=False).numpy()

    timings = []
    for _ in range(timed_runs):
        start = time.perf_counter()
        _ = model(sample, training=False).numpy()
        timings.append(time.perf_counter() - start)

    return float(np.mean(timings) * 1000.0)


def save_confusion_matrix_csv(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    output_path: Path,
) -> None:
    """Save a 2x2 confusion matrix CSV with fixed [0=Normal, 1=ALL] orientation."""
    cm = np.array([[tn, fp], [fn, tp]], dtype=int)
    df = pd.DataFrame(
        cm,
        index=["actual_normal_0", "actual_all_1"],
        columns=["predicted_normal_0", "predicted_all_1"],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path)


def run_cross_dataset_evaluation(
    train_mode: str,
    test_mode: str,
    seed: int = config.FOLD_SEED,
    batch_size: int = config.BATCH_SIZE,
    epochs: int = config.EPOCHS,
    learning_rate: float = config.LEARNING_RATE,
) -> Dict[str, float | int]:
    """Train on one dataset (e.g. ALL_IDB1) and evaluate on the other (e.g. ALL_IDB2).

    Outer test samples from `test_mode` are never mixed into training or validation.
    """
    train_spec = get_dataset_spec(train_mode)
    test_spec = get_dataset_spec(test_mode)

    x_train_all, y_train_all, _ = load_dataset_arrays(train_spec.name)
    x_test, y_test, test_manifest = load_dataset_arrays(test_spec.name)

    indices = np.arange(len(y_train_all))
    inner_train, inner_val = train_test_split(
        indices,
        test_size=config.INNER_VAL_SIZE,
        random_state=seed,
        stratify=y_train_all,
    )

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    train_ds = create_tf_dataset(
        x_train_all[inner_train],
        y_train_all[inner_train],
        batch_size=batch_size,
        training=True,
        seed=seed,
    )
    train_ds = prepare_training_dataset(train_ds, batch_size=batch_size)
    val_ds = create_tf_dataset(
        x_train_all[inner_val],
        y_train_all[inner_val],
        batch_size=batch_size,
        training=False,
        seed=seed,
    )

    out_dir = config.OUTPUTS_DIR / "CROSS_DATASET" / f"{train_spec.name}_to_{test_spec.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "best_model.keras"
    history_file = out_dir / "history.csv"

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

    best_model = load_best_model(checkpoint)
    metrics, probabilities, predictions = evaluate_model(
        best_model, x_test, y_test
    )
    latency_ms = measure_batch1_latency(best_model, x_test[:1])

    save_confusion_matrix_csv(
        metrics["tn"],
        metrics["fp"],
        metrics["fn"],
        metrics["tp"],
        out_dir / "confusion_matrix.csv",
    )

    summary_row = {
        "train_dataset": train_spec.name,
        "test_dataset": test_spec.name,
        "seed": seed,
        "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "best_val_loss": float(min(history.history["val_loss"])),
        "parameters": int(best_model.count_params()),
        "training_seconds": training_seconds,
        "inference_ms_batch1": latency_ms,
        **metrics,
    }
    pd.DataFrame([summary_row]).to_csv(out_dir / "summary_metrics.csv", index=False)

    pred_df = pd.DataFrame(
        {
            "tensor_index": test_manifest["tensor_index"].values,
            "image_name": test_manifest["image_name"].values,
            "dataset_source": test_manifest["dataset_source"].values,
            "true_label": y_test,
            "predicted_label": predictions,
            "prob_normal": probabilities[:, 0],
            "prob_all": probabilities[:, 1],
        }
    )
    pred_df.to_csv(out_dir / "prediction_details.csv", index=False)
    print(f"\n[CROSS_DATASET] {train_spec.name} -> {test_spec.name}: {metrics}")
    return summary_row
