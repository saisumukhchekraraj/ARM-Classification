"""Dataset metadata loading and image preprocessing for ALL-IDB1 and ALL-IDB2."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

import config
from pipeline.dataset_config import (
    get_dataset_spec,
    resolve_project_path,
    to_project_relative_path,
)

IMG_HEIGHT = config.IMG_HEIGHT
IMG_WIDTH = config.IMG_WIDTH
NUM_CHANNELS = config.NUM_CHANNELS


def resolve_image_path(path: str | Path) -> str:
    """Resolve an image path relative to PROJECT_ROOT."""
    return str(resolve_project_path(str(path)))


def load_metadata(dataset_mode: str = "ALL_IDB1") -> pd.DataFrame:
    """Load and validate raw dataset metadata for ALL_IDB1 or ALL_IDB2."""
    spec = get_dataset_spec(dataset_mode)
    if spec.metadata_path is None:
        raise ValueError(f"Dataset '{spec.name}' has no raw metadata file.")

    if not spec.metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found for {spec.name}: {spec.metadata_path}. "
            "Run dataset inspection first."
        )

    df = pd.read_csv(spec.metadata_path)
    required_columns = {"image_path", "image_name", "class_label"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"[{spec.name}] Missing metadata columns: {sorted(missing_columns)}"
        )

    if df["image_path"].isna().any() or df["class_label"].isna().any():
        raise ValueError(
            f"[{spec.name}] Metadata contains missing image_path or class_label values."
        )

    if "is_readable" in df.columns and not df["is_readable"].astype(bool).all():
        bad = df.loc[~df["is_readable"].astype(bool), "image_name"].tolist()
        raise ValueError(f"[{spec.name}] Unreadable images detected: {bad}")

    df = df.copy()
    df["dataset_source"] = spec.name
    df["resolved_image_path"] = df["image_path"].astype(str).apply(resolve_image_path)
    df["image_path"] = df["resolved_image_path"].apply(
        lambda p: to_project_relative_path(Path(p))
    )

    df["class_label"] = pd.to_numeric(df["class_label"], errors="raise")
    if not df["class_label"].isin([0, 1]).all():
        raise ValueError(f"[{spec.name}] Labels must contain only 0 and 1.")
    df["class_label"] = df["class_label"].astype(np.int32)

    missing_files = [
        p for p in df["resolved_image_path"] if not Path(p).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"[{spec.name}] {len(missing_files)} image files are missing. "
            f"Examples: {missing_files[:5]}"
        )

    if set(df["class_label"].unique()) != {0, 1}:
        raise ValueError(f"[{spec.name}] Both classes (0 and 1) must be present.")

    print(f"[{spec.name}] Total images: {len(df)}")
    print(df["class_label"].value_counts().sort_index())
    return df


def load_and_preprocess_image(
    image_path: str | Path,
    label: int,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Decode JPEG/TIFF image, convert to RGB, resize with padding to 224x224x3, normalize to [0, 1]."""
    resolved_path = resolve_project_path(str(image_path))

    with Image.open(resolved_path) as img:
        img.load()
        rgb_img = img.convert("RGB")
        np_img = np.asarray(rgb_img, dtype=np.float32)

    image = tf.convert_to_tensor(np_img, dtype=tf.float32)
    image = tf.ensure_shape(image, [None, None, NUM_CHANNELS])

    image = tf.image.resize_with_pad(
        image,
        target_height=IMG_HEIGHT,
        target_width=IMG_WIDTH,
        method="bilinear",
        antialias=True,
    )

    image = tf.clip_by_value(image / 255.0, 0.0, 1.0)
    image = tf.ensure_shape(image, [IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS])
    image = tf.cast(image, tf.float32)
    label_tensor = tf.cast(label, tf.int32)
    return image, label_tensor


if __name__ == "__main__":
    sample_df = load_metadata("ALL_IDB1")
    sample_row = sample_df.iloc[0]
    img_tensor, lbl_tensor = load_and_preprocess_image(
        sample_row["resolved_image_path"],
        sample_row["class_label"],
    )
    print("Sample image shape:", img_tensor.shape, "dtype:", img_tensor.dtype)
    print("Sample label:", int(lbl_tensor.numpy()))
