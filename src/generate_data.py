import io
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from config import (
    CANVAS_SIZE,
    DATA_DIR,
    METADATA_CSV,
    RANDOM_SEED,
    SOURCE_FINGERPRINTS,
    SYMBOLS_PER_CANVAS,
    TILE_SIZE,
    UNSEEN_SOURCE,
    SourceFingerprint,
)


def create_canvas(fingerprint: SourceFingerprint) -> np.ndarray:
    bg = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), fingerprint["background_rgb"], dtype=np.uint8)
    noise = np.random.normal(0, fingerprint["noise_sigma"], bg.shape).astype(np.int16)
    canvas = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return canvas


def draw_grid(canvas: np.ndarray, spacing: int) -> None:
    if spacing <= 0:
        return
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    grid_color = (200, 200, 200)
    for x in range(0, CANVAS_SIZE, spacing):
        draw.line([(x, 0), (x, CANVAS_SIZE - 1)], fill=grid_color, width=1)
    for y in range(0, CANVAS_SIZE, spacing):
        draw.line([(0, y), (CANVAS_SIZE - 1, y)], fill=grid_color, width=1)
    canvas[:] = np.array(img)


def draw_symbol(
    draw: ImageDraw.ImageDraw,
    symbol_class: str,
    cx: int,
    cy: int,
    size: int,
    line_weight: int,
) -> None:
    half = size // 2
    x0, y0 = cx - half, cy - half
    x1, y1 = cx + half, cy + half
    color = (0, 0, 0)

    if symbol_class == "circle":
        draw.ellipse([x0, y0, x1, y1], outline=color, width=line_weight)
    elif symbol_class == "square":
        draw.rectangle([x0, y0, x1, y1], outline=color, width=line_weight)
    elif symbol_class == "triangle":
        points = [(cx, y0), (x0, y1), (x1, y1)]
        draw.polygon(points, outline=color)
        for i in range(line_weight):
            offset_points = [
                (cx, y0 + i),
                (x0 + i, y1 - i),
                (x1 - i, y1 - i),
            ]
            draw.polygon(offset_points, outline=color)
    elif symbol_class == "cross":
        draw.line([(cx - half, cy), (cx + half, cy)], fill=color, width=line_weight)
        draw.line([(cx, cy - half), (cx, cy + half)], fill=color, width=line_weight)


def place_symbols_on_canvas(
    canvas: np.ndarray,
    fingerprint: SourceFingerprint,
    num_symbols: int,
) -> list[dict[str, int | str]]:
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    symbol_size = 40
    margin = symbol_size + 10
    placements: list[dict[str, int | str]] = []

    weights = fingerprint["class_weights"]
    class_names = list(weights.keys())
    class_probs = [weights[c] for c in class_names]

    for _ in range(num_symbols):
        cx = random.randint(margin, CANVAS_SIZE - margin)
        cy = random.randint(margin, CANVAS_SIZE - margin)
        symbol_class = random.choices(class_names, weights=class_probs, k=1)[0]
        draw_symbol(draw, symbol_class, cx, cy, symbol_size, fingerprint["line_weight"])
        placements.append({"cx": cx, "cy": cy, "symbol_class": symbol_class})

    canvas[:] = np.array(img)
    return placements


def apply_jpeg_compression(canvas: np.ndarray, quality: int) -> np.ndarray:
    img = Image.fromarray(canvas)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    compressed = np.array(Image.open(buffer))
    return compressed


def tile_canvas(
    canvas: np.ndarray,
    placements: list[dict[str, int | str]],
) -> list[tuple[np.ndarray, str]]:
    tiles: list[tuple[np.ndarray, str]] = []
    num_tiles = CANVAS_SIZE // TILE_SIZE

    for row in range(num_tiles):
        for col in range(num_tiles):
            y0 = row * TILE_SIZE
            x0 = col * TILE_SIZE
            y1 = y0 + TILE_SIZE
            x1 = x0 + TILE_SIZE
            tile = canvas[y0:y1, x0:x1].copy()

            label = "background"
            for p in placements:
                if x0 <= p["cx"] < x1 and y0 <= p["cy"] < y1:
                    label = str(p["symbol_class"])
                    break

            tiles.append((tile, label))

    return tiles


def generate_all_data() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, str]] = []

    for source_id, fingerprint in SOURCE_FINGERPRINTS.items():
        source_dir = DATA_DIR / source_id
        source_dir.mkdir(parents=True, exist_ok=True)

        canvas = create_canvas(fingerprint)
        draw_grid(canvas, fingerprint["grid_spacing"])
        placements = place_symbols_on_canvas(canvas, fingerprint, SYMBOLS_PER_CANVAS)
        canvas = apply_jpeg_compression(canvas, fingerprint["jpeg_quality"])
        tiles = tile_canvas(canvas, placements)

        for idx, (tile_arr, label) in enumerate(tiles):
            tile_path = source_dir / f"tile_{idx:04d}.png"
            Image.fromarray(tile_arr).save(tile_path)
            records.append(
                {
                    "path": str(tile_path.relative_to(DATA_DIR)),
                    "source_id": source_id,
                    "label": label,
                }
            )

    df = pd.DataFrame(records)
    df_train = df[df["source_id"] != UNSEEN_SOURCE]
    df_train.to_csv(METADATA_CSV, index=False)

    unseen_csv = DATA_DIR / "metadata_unseen.csv"
    df_unseen = df[df["source_id"] == UNSEEN_SOURCE]
    df_unseen.to_csv(unseen_csv, index=False)

    print(f"Generated {len(df)} tiles across {len(SOURCE_FINGERPRINTS)} sources")
    print(f"  Training pool: {len(df_train)} tiles (sources 1-6)")
    print(f"  Unseen holdout: {len(df_unseen)} tiles ({UNSEEN_SOURCE})")
    print(f"Label distribution:\n{df['label'].value_counts().to_string()}")


if __name__ == "__main__":
    generate_all_data()
