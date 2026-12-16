"""Raw dataset inspection for ALL-IDB1 and ALL-IDB2.

Validates image readability, formats (JPEG/TIFF), dimensions, channels,
SHA-256 duplicates, filename-derived labels (with biological interpretation
0=Normal, 1=ALL), and ALL-IDB1 XYC blast coordinate files.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image

from pipeline.dataset_config import (
    DatasetSpec,
    expand_dataset_modes,
    get_dataset_spec,
    to_project_relative_path,
)


def calculate_sha256(image_path: Path) -> str:
    """Calculate SHA-256 hash of an image file."""
    sha256 = hashlib.sha256()
    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def extract_label(filename: str) -> Optional[int]:
    """Extract biological class label from ALL-IDB filename suffix.

    Biological convention (verified against ALL-IDB1 XYC coordinate files):
        ImXXX_0.<ext> -> 0 (Normal; XYC has no blast coordinates)
        ImXXX_1.<ext> -> 1 (ALL; XYC contains lymphoblast coordinates)
    """
    match = re.search(r"_(\d+)$", Path(filename).stem)
    if match:
        value = int(match.group(1))
        if value in (0, 1):
            return value
    return None


def inspect_xyc_file(xyc_path: Path) -> Tuple[bool, bool, int]:
    """Inspect an ALL-IDB1 XYC annotation file.

    Returns:
        (exists, has_coordinates, point_count)
    """
    if not xyc_path.is_file():
        return False, False, 0

    with open(xyc_path, "r", encoding="utf-8", errors="replace") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    return True, len(lines) > 0, len(lines)


def _find_image_files(spec: DatasetSpec) -> List[Path]:
    if spec.image_dir is None or not spec.image_dir.is_dir():
        raise FileNotFoundError(
            f"Raw image directory not found for {spec.name}: {spec.image_dir}"
        )

    allowed_exts = {ext.lower() for ext in spec.extensions}
    image_paths = [
        p
        for p in sorted(spec.image_dir.iterdir())
        if p.is_file() and p.suffix.lower() in allowed_exts
    ]
    return image_paths


def inspect_dataset(dataset_mode: str = "ALL_IDB1") -> pd.DataFrame:
    """Inspect a single raw dataset (ALL_IDB1 or ALL_IDB2) and save its metadata CSV."""
    spec = get_dataset_spec(dataset_mode)
    if spec.raw_dir is None or spec.metadata_path is None:
        raise ValueError(
            f"Dataset '{spec.name}' does not have raw data to inspect."
        )

    spec.metadata_dir.mkdir(parents=True, exist_ok=True)
    image_paths = _find_image_files(spec)
    print(f"\n[{spec.name}] Found {len(image_paths)} image files in {spec.image_dir}")

    records: List[Dict] = []
    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                image.load()
                width, height = image.size
                image_format = image.format
                image_mode = image.mode
                channels = len(image.getbands())
                readable = True
        except Exception as error:
            print(f"[{spec.name}] Unreadable image: {image_path.name} ({error})")
            width = None
            height = None
            image_format = None
            image_mode = None
            channels = None
            readable = False

        label = extract_label(image_path.name)
        image_hash = calculate_sha256(image_path)

        xyc_rel_path: Optional[str] = None
        xyc_nonempty = False
        xyc_point_count = 0
        if spec.xyc_dir is not None:
            xyc_path = spec.xyc_dir / f"{image_path.stem}.xyc"
            xyc_exists, xyc_nonempty, xyc_point_count = inspect_xyc_file(xyc_path)
            if xyc_exists:
                xyc_rel_path = to_project_relative_path(xyc_path)

        records.append(
            {
                "image_path": to_project_relative_path(image_path),
                "image_name": image_path.name,
                "dataset_source": spec.name,
                "class_label": label,
                "patient_id": None,
                "width": width,
                "height": height,
                "image_format": image_format,
                "image_mode": image_mode,
                "channels": channels,
                "xyc_path": xyc_rel_path,
                "xyc_nonempty": xyc_nonempty,
                "xyc_point_count": xyc_point_count,
                "sha256": image_hash,
                "is_readable": readable,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"No valid images found for {spec.name} in {spec.image_dir}")

    df["is_duplicate"] = df.duplicated(subset=["sha256"], keep=False)

    # Check for conflicting labels among identical image hashes
    hash_label_counts = df.groupby("sha256")["class_label"].nunique(dropna=True)
    conflicting_hashes = hash_label_counts[hash_label_counts > 1].index.tolist()
    if conflicting_hashes:
        print(
            f"[{spec.name}] WARNING: Conflicting labels found for duplicate hashes: "
            f"{conflicting_hashes}"
        )

    df.to_csv(spec.metadata_path, index=False)

    _print_inspection_report(spec, df)
    return df


def _print_inspection_report(spec: DatasetSpec, df: pd.DataFrame) -> None:
    print(f"\n========== {spec.name} DATASET REPORT ==========")
    print(f"Total images: {len(df)}")
    print("\nClass distribution (0=Normal, 1=ALL):")
    print(df["class_label"].value_counts(dropna=False).sort_index())
    print("\nImage dimensions:")
    print(df.groupby(["width", "height"], dropna=False).size())
    print("\nImage formats:")
    print(df["image_format"].value_counts(dropna=False))
    print("\nImage modes:")
    print(df["image_mode"].value_counts(dropna=False))
    print("\nChannel distribution:")
    print(df["channels"].value_counts(dropna=False))
    print("\nUnreadable images:", df.loc[~df["is_readable"], "image_name"].tolist())
    print("Missing labels:", df.loc[df["class_label"].isna(), "image_name"].tolist())

    if spec.xyc_dir is not None:
        print(
            "Images without XYC files:",
            df.loc[df["xyc_path"].isna(), "image_name"].tolist(),
        )
        print(
            "ALL (label=1) images with empty XYC:",
            df.loc[
                (df["class_label"] == 1) & (~df["xyc_nonempty"]),
                "image_name",
            ].tolist(),
        )

    duplicates = df.loc[df["is_duplicate"], ["image_name", "class_label", "sha256"]]
    print(f"Duplicate image rows: {len(duplicates)}")
    if not duplicates.empty:
        print(duplicates.to_string(index=False))

    print(f"\nMetadata saved to: {spec.metadata_path}")


def inspect_all(mode: str = "all") -> Dict[str, pd.DataFrame]:
    """Inspect one or all raw datasets."""
    modes = expand_dataset_modes(mode, include_combined=False)
    return {m: inspect_dataset(m) for m in modes}


if __name__ == "__main__":
    inspect_all("all")
