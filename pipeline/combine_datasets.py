"""Combine processed ALL-IDB1 and ALL-IDB2 datasets into Data/Processed/COMBINED."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from pipeline.dataset_config import get_dataset_spec
from pipeline.dataset_loader import load_dataset_arrays


def combine_processed_datasets() -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load processed ALL-IDB1 and ALL-IDB2, validate, and merge into COMBINED."""
    idb1_images, idb1_labels, idb1_manifest = load_dataset_arrays("ALL_IDB1")
    idb2_images, idb2_labels, idb2_manifest = load_dataset_arrays("ALL_IDB2")

    combined_images = np.concatenate([idb1_images, idb2_images], axis=0).astype(
        np.float32
    )
    combined_labels = np.concatenate([idb1_labels, idb2_labels], axis=0).astype(
        np.int32
    )

    combined_manifest = pd.concat(
        [idb1_manifest, idb2_manifest],
        axis=0,
        ignore_index=True,
    )
    combined_manifest["tensor_index"] = np.arange(len(combined_manifest), dtype=np.int64)

    # Check for cross-dataset duplicate hashes and label conflicts
    if "image_hash" in combined_manifest.columns:
        valid_hashes = combined_manifest.dropna(subset=["image_hash"])
        dup_mask = valid_hashes.duplicated(subset=["image_hash"], keep=False)
        if dup_mask.any():
            dup_df = valid_hashes.loc[
                dup_mask,
                ["image_name", "dataset_source", "class_label", "image_hash"],
            ]
            conflicts = dup_df.groupby("image_hash")["class_label"].nunique()
            conflicting = conflicts[conflicts > 1]
            if not conflicting.empty:
                raise ValueError(
                    f"Conflicting labels across duplicate image hashes: "
                    f"{conflicting.index.tolist()}"
                )
            print(
                f"[COMBINED] Warning: {len(dup_df)} rows share duplicate image hashes "
                "(labels are consistent)."
            )
        combined_manifest["is_duplicate"] = combined_manifest["image_hash"].duplicated(
            keep=False
        )

    combined_spec = get_dataset_spec("COMBINED")
    combined_spec.processed_dir.mkdir(parents=True, exist_ok=True)

    np.save(combined_spec.images_npy, combined_images)
    np.save(combined_spec.labels_npy, combined_labels)
    combined_manifest.to_csv(combined_spec.manifest_csv, index=False)

    print("\n========== COMBINED DATASET SAVED ==========")
    print("Images shape:", combined_images.shape, "dtype:", combined_images.dtype)
    print("Labels shape:", combined_labels.shape, "dtype:", combined_labels.dtype)
    print(
        "Source counts:",
        combined_manifest["dataset_source"].value_counts().to_dict(),
    )
    print(
        "Class distribution:",
        dict(zip(*np.unique(combined_labels, return_counts=True))),
    )
    print(f"Saved to: {combined_spec.processed_dir}")

    return combined_images, combined_labels, combined_manifest


if __name__ == "__main__":
    combine_processed_datasets()
