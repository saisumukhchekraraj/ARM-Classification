"""Model compilation, augmentation, callbacks, and optional final-model training."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

import config as config
from models.arm_net import build_arm_net
from pipeline.dataset_config import get_dataset_spec
from pipeline.dataset_loader import create_tf_dataset, load_dataset_arrays

def make_augmentation() -> tf.keras.Sequential:
    """Create training-only spatial data augmentation pipeline."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(mode="horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(
                factor=15 / 360,
                fill_mode="reflect",
            ),
        ],
        name="training_augmentation",
    )


def prepare_training_dataset(
    dataset: tf.data.Dataset,
    batch_size: int = config.BATCH_SIZE,
) -> tf.data.Dataset:
    """Apply training-only augmentation and re-batch."""
    augmentation = make_augmentation()

    def augment_image(image: tf.Tensor, label: tf.Tensor):
        return augmentation(image, training=True), label

    dataset = dataset.unbatch()
    dataset = dataset.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    return dataset.prefetch(tf.data.AUTOTUNE)


def compile_arm_net(
    learning_rate: float = config.LEARNING_RATE,
    dropout_rate: float = config.DROPOUT_RATE,
) -> tf.keras.Model:
    """Build and compile ARM-Net with Adam optimizer and SparseCategoricalCrossentropy."""
    model = build_arm_net(
        input_shape=config.INPUT_SHAPE,
        num_classes=config.NUM_CLASSES,
        dropout_rate=dropout_rate,
        bn_momentum=config.BN_MOMENTUM,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def make_callbacks(
    checkpoint_path: Path,
    history_path: Path,
) -> List[tf.keras.callbacks.Callback]:
    """Create standard ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, and CSVLogger."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_delta=config.MIN_DELTA,
            min_lr=config.MIN_LR,
            mode="min",
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            min_delta=config.MIN_DELTA,
            restore_best_weights=True,
            mode="min",
        ),
        tf.keras.callbacks.CSVLogger(str(history_path)),
    ]

def train_final_model(
    dataset_mode: str,
    seed: int = config.FOLD_SEED,
    batch_size: int = config.BATCH_SIZE,
    epochs: int = config.EPOCHS,
    learning_rate: float = config.LEARNING_RATE,
) -> Path:
    """Train a final deployment model on all available data (using an inner val split for early stopping).

    Note: Because no held-out test set exists here, training/validation metrics are
    NOT reported as unbiased test performance.
    """
    spec = get_dataset_spec(dataset_mode)
    images, labels, _ = load_dataset_arrays(spec.name)

    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=config.INNER_VAL_SIZE,
        random_state=seed,
        stratify=labels,
    )

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    train_ds = create_tf_dataset(
        images[train_idx],
        labels[train_idx],
        batch_size=batch_size,
        training=True,
        seed=seed,
    )
    train_ds = prepare_training_dataset(train_ds, batch_size=batch_size)
    val_ds = create_tf_dataset(
        images[val_idx],
        labels[val_idx],
        batch_size=batch_size,
        training=False,
        seed=seed,
    )

    models_dir = spec.output_dir / "models"
    histories_dir = spec.output_dir / "histories"
    models_dir.mkdir(parents=True, exist_ok=True)
    histories_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = models_dir / "final_model.keras"
    history_file = histories_dir / "final_model.csv"

    model = compile_arm_net(learning_rate=learning_rate)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=make_callbacks(checkpoint, history_file),
        verbose=1,
    )

    print(
        f"[{spec.name}] Final model saved to {checkpoint}. "
        "(Not evaluated as an unbiased test result.)"
    )
    return checkpoint
