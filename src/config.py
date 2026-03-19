from pathlib import Path
from typing import TypedDict


class SourceFingerprint(TypedDict):
    background_rgb: tuple[int, int, int]
    noise_sigma: float
    line_weight: int
    jpeg_quality: int
    grid_spacing: int
    class_weights: dict[str, float]


SOURCE_FINGERPRINTS: dict[str, SourceFingerprint] = {
    "source_1": {
        "background_rgb": (250, 245, 230),
        "noise_sigma": 2.0,
        "line_weight": 3,
        "jpeg_quality": 95,
        "grid_spacing": 0,
        "class_weights": {"circle": 0.6, "square": 0.3, "triangle": 0.05, "cross": 0.05},
    },
    "source_2": {
        "background_rgb": (225, 230, 248),
        "noise_sigma": 6.0,
        "line_weight": 1,
        "jpeg_quality": 72,
        "grid_spacing": 32,
        "class_weights": {"circle": 0.05, "square": 0.05, "triangle": 0.6, "cross": 0.3},
    },
    "source_3": {
        "background_rgb": (230, 248, 230),
        "noise_sigma": 1.5,
        "line_weight": 3,
        "jpeg_quality": 92,
        "grid_spacing": 64,
        "class_weights": {"circle": 0.3, "square": 0.6, "triangle": 0.05, "cross": 0.05},
    },
    "source_4": {
        "background_rgb": (248, 228, 235),
        "noise_sigma": 5.0,
        "line_weight": 2,
        "jpeg_quality": 78,
        "grid_spacing": 0,
        "class_weights": {"circle": 0.05, "square": 0.05, "triangle": 0.3, "cross": 0.6},
    },
    "source_5": {
        "background_rgb": (235, 232, 250),
        "noise_sigma": 8.0,
        "line_weight": 1,
        "jpeg_quality": 60,
        "grid_spacing": 48,
        "class_weights": {"circle": 0.25, "square": 0.25, "triangle": 0.25, "cross": 0.25},
    },
    "source_6": {
        "background_rgb": (228, 248, 242),
        "noise_sigma": 3.0,
        "line_weight": 2,
        "jpeg_quality": 85,
        "grid_spacing": 24,
        "class_weights": {"circle": 0.25, "square": 0.25, "triangle": 0.25, "cross": 0.25},
    },
    "source_7": {
        "background_rgb": (212, 212, 218),
        "noise_sigma": 7.0,
        "line_weight": 1,
        "jpeg_quality": 55,
        "grid_spacing": 16,
        "class_weights": {"circle": 0.25, "square": 0.25, "triangle": 0.25, "cross": 0.25},
    },
}

SYMBOL_CLASSES: list[str] = ["circle", "square", "triangle", "cross"]
NUM_CLASSES: int = len(SYMBOL_CLASSES) + 1

CANVAS_SIZE: int = 2048
TILE_SIZE: int = 128
SYMBOLS_PER_CANVAS: int = 150

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"
METADATA_CSV: Path = DATA_DIR / "metadata.csv"

TRAIN_SOURCES: list[str] = ["source_1", "source_2", "source_3", "source_4"]
UNSEEN_SOURCE: str = "source_7"

BATCH_SIZE: int = 64
LEARNING_RATE: float = 5e-4
NUM_EPOCHS: int = 30
RANDOM_SEED: int = 42
