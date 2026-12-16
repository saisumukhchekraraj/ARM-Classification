"""Unified dataset loader and integrity validator for ALL_IDB1, ALL_IDB2, and COMBINED."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

import config
from pipeline.dataset_config import get_dataset_spec


def load_dataset_arrays(
    dataset_mode: str = "ALL_IDB1",
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load and validate processed images, labels, and manifest for a dataset mode."""
    spec = get_dataset_spec(dataset_mode)

    for path in (spec.images_npy, spec.labels_npy, spec.manifest_csv):
        if not path.is_file():
            raise FileNotFoundError(
                f"[{spec.name}] Required processed file not found: {path}. "
                "Run preprocessing first."
            )

    images = np.load(spec.images_npy)
    labels = np.load(spec.labels_npy)
    manifest = pd.read_csv(spec.manifest_csv)

    required_cols = {
        "image_name",
        "image_path",
        "dataset_source",
        "class_label",
        "tensor_index",
    }
    missing_cols = required_cols - set(manifest.columns)
    if missing_cols:
        raise ValueError(
            f"[{spec.name}] Manifest missing required columns: {sorted(missing_cols)}"
        )

    expected_shape = (
        len(labels),
        config.IMG_HEIGHT,
        config.IMG_WIDTH,
        config.NUM_CHANNELS,
    )
    if images.shape != expected_shape:
        raise ValueError(
            f"[{spec.name}] Unexpected image shape {images.shape}; expected {expected_shape}"
        )

    if labels.ndim != 1:
        raise ValueError(f"[{spec.name}] Labels must be 1D, got {labels.shape}")

    if len(manifest) != len(images):
        raise ValueError(
            f"[{spec.name}] Manifest length ({len(manifest)}) != images length ({len(images)})."
        )

    if not np.issubdtype(images.dtype, np.floating):
        raise TypeError(f"[{spec.name}] Expected float images, got {images.dtype}")

    if not np.isfinite(images).all():
        raise ValueError(f"[{spec.name}] Images contain NaN or infinite values.")

    if images.min() < 0.0 or images.max() > 1.0:
        raise ValueError(
            f"[{spec.name}] Image values [{images.min()}, {images.max()}] outside [0, 1]."
        )

    if not np.array_equal(
        manifest["tensor_index"].to_numpy(dtype=np.int64),
        np.arange(len(images), dtype=np.int64),
    ):
        raise ValueError(
            f"[{spec.name}] Manifest tensor_index must map consecutively 0..N-1."
        )

    if manifest["image_path"].duplicated().any():
        raise ValueError(f"[{spec.name}] Duplicate image_path entries in manifest.")

    labels_int = labels.astype(np.int32)
    manifest_labels = manifest["class_label"].to_numpy(dtype=np.int32)
    if not np.array_equal(labels_int, manifest_labels):
        raise ValueError(f"[{spec.name}] labels.npy does not match manifest class_label.")

    if not set(np.unique(labels_int)).issubset({0, 1}) or len(np.unique(labels_int)) < 2:
        raise ValueError(f"[{spec.name}] Labels must contain both classes 0 and 1.")

    if "image_hash" in manifest.columns:
        valid_hashes = manifest.dropna(subset=["image_hash"])
        if not valid_hashes.empty:
            hash_label_counts = valid_hashes.groupby("image_hash")["class_label"].nunique()
            conflicts = hash_label_counts[hash_label_counts > 1]
            if not conflicts.empty:
                raise ValueError(
                    f"[{spec.name}] Conflicting labels for duplicate image hashes: "
                    f"{conflicts.index.tolist()}"
                )

    print(f"[{spec.name}] Dataset integrity validation passed.")
    print(f"  Images: {images.shape} ({images.dtype}), range [{images.min():.4f}, {images.max():.4f}]")
    print(f"  Classes [0=Normal, 1=ALL]: {np.bincount(labels_int, minlength=2).tolist()}")
    print(f"  Sources: {manifest['dataset_source'].value_counts().to_dict()}")

    return images.astype(np.float32), labels_int, manifest


def create_tf_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = config.BATCH_SIZE,
    training: bool = False,
    seed: int = config.FOLD_SEED,
) -> tf.data.Dataset:
    """Create a TensorFlow Dataset from NumPy arrays."""
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(images),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def get_stratified_splits(
    dataset_mode: str = "ALL_IDB1",
    test_size: float = 0.2,
    val_size: float = 0.15,
    seed: int = config.FOLD_SEED,
    batch_size: int = config.BATCH_SIZE,
) -> Dict[str, tf.data.Dataset]:
    """Create leak-free stratified train/validation/test tf.data.Datasets."""
    images, labels, _ = load_dataset_arrays(dataset_mode)
    indices = np.arange(len(labels))

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size,
        random_state=seed + 1,
        stratify=labels[train_val_idx],
    )

    return {
        "train": create_tf_dataset(
            images[train_idx], labels[train_idx], batch_size=batch_size, training=True, seed=seed
        ),
        "validation": create_tf_dataset(
            images[val_idx], labels[val_idx], batch_size=batch_size, training=False, seed=seed
        ),
        "test": create_tf_dataset(
            images[test_idx], labels[test_idx], batch_size=batch_size, training=False, seed=seed
        ),
    }


if __name__ == "__main__":
    for mode in ("ALL_IDB1", "ALL_IDB2", "COMBINED"):
        spec = get_dataset_spec(mode)
        if spec.images_npy.is_file():
            load_dataset_arrays(mode)
        else:
            print(f"[{mode}] Not yet preprocessed ({spec.images_npy}).")
