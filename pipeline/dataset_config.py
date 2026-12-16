"""Dataset-specific configuration and path resolution for ALL-IDB1, ALL-IDB2, and COMBINED."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import config


@dataclass(frozen=True)
class DatasetSpec:
    """Configuration for a single raw/processed dataset."""

    name: str
    raw_dir: Optional[Path]
    image_dir: Optional[Path]
    xyc_dir: Optional[Path]
    metadata_dir: Optional[Path]
    metadata_filename: Optional[str]
    processed_dir: Path
    output_dir: Path
    extensions: Tuple[str, ...] = config.SUPPORTED_IMAGE_EXTENSIONS

    @property
    def metadata_path(self) -> Optional[Path]:
        if self.metadata_dir is None or self.metadata_filename is None:
            return None
        return self.metadata_dir / self.metadata_filename

    @property
    def images_npy(self) -> Path:
        return self.processed_dir / "images.npy"

    @property
    def labels_npy(self) -> Path:
        return self.processed_dir / "labels.npy"

    @property
    def manifest_csv(self) -> Path:
        return self.processed_dir / "preprocessing_manifest.csv"


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "ALL_IDB1": DatasetSpec(
        name="ALL_IDB1",
        raw_dir=config.ALL_IDB1_RAW_DIR,
        image_dir=config.ALL_IDB1_RAW_DIR / "im",
        xyc_dir=config.ALL_IDB1_RAW_DIR / "xyc",
        metadata_dir=config.ALL_IDB1_RAW_DIR / "metadata",
        metadata_filename="metadata_all_idb1.csv",
        processed_dir=config.ALL_IDB1_PROCESSED_DIR,
        output_dir=config.OUTPUTS_DIR / "ALL_IDB1",
        extensions=(".jpg", ".jpeg", ".tif", ".tiff"),
    ),
    "ALL_IDB2": DatasetSpec(
        name="ALL_IDB2",
        raw_dir=config.ALL_IDB2_RAW_DIR,
        image_dir=config.ALL_IDB2_RAW_DIR / "img",
        xyc_dir=None,
        metadata_dir=config.ALL_IDB2_RAW_DIR / "metadata",
        metadata_filename="metadata_all_idb2.csv",
        processed_dir=config.ALL_IDB2_PROCESSED_DIR,
        output_dir=config.OUTPUTS_DIR / "ALL_IDB2",
        extensions=(".tif", ".tiff", ".jpg", ".jpeg"),
    ),
    "COMBINED": DatasetSpec(
        name="COMBINED",
        raw_dir=None,
        image_dir=None,
        xyc_dir=None,
        metadata_dir=None,
        metadata_filename=None,
        processed_dir=config.COMBINED_PROCESSED_DIR,
        output_dir=config.OUTPUTS_DIR / "COMBINED",
    ),
}

MODE_ALIASES: Dict[str, str] = {
    "idb1": "ALL_IDB1",
    "all_idb1": "ALL_IDB1",
    "all-idb1": "ALL_IDB1",
    "idb2": "ALL_IDB2",
    "all_idb2": "ALL_IDB2",
    "all-idb2": "ALL_IDB2",
    "combined": "COMBINED",
}

RAW_DATASET_MODES: Tuple[str, ...] = ("ALL_IDB1", "ALL_IDB2")
ALL_DATASET_MODES: Tuple[str, ...] = ("ALL_IDB1", "ALL_IDB2", "COMBINED")


def normalize_dataset_mode(mode: str) -> str:
    """Normalize CLI/user dataset mode string to canonical dataset name."""
    key = mode.strip().lower()
    if key not in MODE_ALIASES:
        valid = ", ".join(sorted(set(MODE_ALIASES.keys())))
        raise ValueError(f"Unsupported dataset mode '{mode}'. Valid options: {valid}")
    return MODE_ALIASES[key]


def expand_dataset_modes(mode: str, include_combined: bool = True) -> List[str]:
    """Expand 'all' or a single mode into an ordered list of canonical dataset names."""
    key = mode.strip().lower()
    if key == "all":
        return list(ALL_DATASET_MODES if include_combined else RAW_DATASET_MODES)
    return [normalize_dataset_mode(mode)]


def get_dataset_spec(mode: str) -> DatasetSpec:
    """Return the DatasetSpec for a given dataset mode."""
    canonical = normalize_dataset_mode(mode)
    return DATASET_SPECS[canonical]


def to_project_relative_path(path: Path) -> str:
    """Convert a path under PROJECT_ROOT to a portable POSIX relative path string."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(config.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_project_path(path_str: str) -> Path:
    """Resolve a project-relative or absolute path string to an absolute Path."""
    path = Path(str(path_str)).expanduser()
    if not path.is_absolute():
        path = config.PROJECT_ROOT / path
    return path.resolve()
