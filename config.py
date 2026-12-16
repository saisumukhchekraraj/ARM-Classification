"""Centralized configuration for the ARM-Classification project."""

from pathlib import Path

# Project root resolved dynamically from this file's location
PROJECT_ROOT = Path(__file__).resolve().parent

# Raw data directories
RAW_DATA_DIR = PROJECT_ROOT / "Data" / "Raw"
ALL_IDB1_RAW_DIR = RAW_DATA_DIR / "ALL_IDB1"
ALL_IDB2_RAW_DIR = RAW_DATA_DIR / "ALL_IDB2"

# Processed data directories
PROCESSED_DATA_DIR = PROJECT_ROOT / "Data" / "Processed"
ALL_IDB1_PROCESSED_DIR = PROCESSED_DATA_DIR / "ALL_IDB1"
ALL_IDB2_PROCESSED_DIR = PROCESSED_DATA_DIR / "ALL_IDB2"
COMBINED_PROCESSED_DIR = PROCESSED_DATA_DIR / "COMBINED"

# Output directories
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Image & preprocessing parameters
IMG_HEIGHT = 224
IMG_WIDTH = 224
NUM_CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS)
RESIZE_METHOD = "resize_with_pad"
NORMALIZATION = "0-1"

# Biological class mapping (verified against ALL-IDB1 XYC blast coordinates)
# Filename suffix _0 -> Normal (no blast coordinates)
# Filename suffix _1 -> ALL (blast coordinates present in XYC)
CLASS_NAMES = {
    0: "Normal",
    1: "ALL",
}
NUM_CLASSES = 2
LABEL_ORDER = [0, 1]

# Supported image extensions (case-insensitive)
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".tif", ".tiff")

# Training & cross-validation defaults
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 8
EPOCHS = 50
N_SPLITS = 5
FOLD_SEED = 42
MODEL_SEEDS = [42]
INNER_VAL_SIZE = 0.25
DROPOUT_RATE = 0.5
BN_MOMENTUM = 0.9

# Callback parameters
EARLY_STOPPING_PATIENCE = 12
REDUCE_LR_PATIENCE = 4
REDUCE_LR_FACTOR = 0.5
MIN_LR = 1e-6
MIN_DELTA = 0.001

# Expected BatchNormalization layer count in ARM-Net
EXPECTED_ARM_NET_BN_LAYERS = 23