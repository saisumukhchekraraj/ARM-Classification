"""End-to-end preprocessing pipeline for ALL-IDB1, ALL-IDB2, and COMBINED."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

import config
from pipeline.combine_datasets import combine_processed_datasets
from pipeline.data_inspection import inspect_dataset
from pipeline.data_preprocessing import (
    IMG_HEIGHT,
    IMG_WIDTH,
    NUM_CHANNELS,
    load_and_preprocess_image,
    load_metadata,
)
from pipeline.dataset_config import expand_dataset_modes, get_dataset_spec


def save_processed_data(
    df: pd.DataFrame,
    dataset_mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess images listed in metadata DataFrame and save arrays + manifest."""
    spec = get_dataset_spec(dataset_mode)
    spec.processed_dir.mkdir(parents=True, exist_ok=True)

    processed_images = []
    processed_labels = []

    for _, row in df.iterrows():
        image_path = row.get("resolved_image_path", row["image_path"])
        label = int(row["class_label"])

        image, label_tensor = load_and_preprocess_image(image_path, label)
        processed_images.append(image.numpy())
        processed_labels.append(int(label_tensor.numpy()))

    images_array = np.stack(processed_images, axis=0).astype(np.float32)
    labels_array = np.array(processed_labels, dtype=np.int32)

    np.save(spec.images_npy, images_array)
    np.save(spec.labels_npy, labels_array)

    manifest_cols = {
        "image_name": df["image_name"].values,
        "image_path": df["image_path"].values,
        "dataset_source": df["dataset_source"].values,
        "class_label": labels_array,
        "original_width": df["width"].values if "width" in df.columns else None,
        "original_height": df["height"].values if "height" in df.columns else None,
        "processed_width": IMG_WIDTH,
        "processed_height": IMG_HEIGHT,
        "channels": NUM_CHANNELS,
        "tensor_index": np.arange(len(df), dtype=np.int64),
        "image_hash": df["sha256"].values if "sha256" in df.columns else None,
        "normalization": config.NORMALIZATION,
        "resize_method": config.RESIZE_METHOD,
    }

    optional_cols = (
        "patient_id",
        "image_format",
        "image_mode",
        "xyc_path",
        "xyc_nonempty",
        "xyc_point_count",
        "is_duplicate",
    )
    for col in optional_cols:
        if col in df.columns:
            manifest_cols[col] = df[col].values

    processed_df = pd.DataFrame(manifest_cols)
    processed_df.to_csv(spec.manifest_csv, index=False)

    print(f"\n========== {spec.name} PROCESSING COMPLETE ==========")
    print("Images shape:", images_array.shape, "dtype:", images_array.dtype)
    print("Labels shape:", labels_array.shape, "dtype:", labels_array.dtype)
    print(
        f"Pixel range: [{images_array.min():.6f}, {images_array.max():.6f}]"
    )
    print("Class distribution:", dict(zip(*np.unique(labels_array, return_counts=True))))
    print(f"Saved to: {spec.processed_dir}")

    return images_array, labels_array


def preprocess_dataset(
    dataset_mode: str = "all",
    run_inspection_if_missing: bool = True,
) -> None:
    """Preprocess ALL-IDB1, ALL-IDB2, and/or COMBINED datasets."""
    modes = expand_dataset_modes(dataset_mode, include_combined=True)

    for mode in modes:
        if mode == "COMBINED":
            continue
        spec = get_dataset_spec(mode)
        if not spec.metadata_path.is_file():
            if run_inspection_if_missing:
                inspect_dataset(mode)
            else:
                raise FileNotFoundError(
                    f"Metadata missing for {mode}: {spec.metadata_path}"
                )
        df = load_metadata(mode)
        save_processed_data(df, mode)

    if "COMBINED" in modes:
        combine_processed_datasets()


if __name__ == "__main__":
    preprocess_dataset("all")
