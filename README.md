# Data Leakage in Tile-Based Vision Models

## The Problem

A team trains an object detection model on tiled images extracted from CAD plans. They randomly shuffle all tiles into train/test splits, train the model, and report 88% accuracy. The model ships. Then it meets a real contractor's plans it has never seen before, and accuracy drops to 66%.

Nothing changed about the model. The weights are identical. The only difference is the test data. The 88% was never real. It was an artifact of data leakage.

This repository is a minimal, reproducible proof-of-concept that demonstrates exactly how and why this happens.

---

## 1. The Source Documents

We synthesize 7 "source documents" that simulate exports from different CAD environments. Each source has a unique statistical fingerprint: a specific background color, noise level, line weight, JPEG compression quality, and grid overlay. These properties are applied uniformly across the entire document, just as a real CAD export applies uniform rendering settings.

To a human glancing at the tiles, these differences are barely perceptible. To a convolutional neural network operating on raw pixel intensities, they are trivially distinguishable.

![Source fingerprints](output/fig1_source_fingerprints.png)

Sources 1 through 4 (blue borders) are used for training. Sources 5 and 6 (orange borders) are held-out OOD test sets. Source 7 (red border) is a maximally alien unseen source with a cool gray background, heavy compression, and dense grid lines.

Zooming into pure background crops and measuring their pixel statistics makes the per-source signatures concrete. Note the differences in mean RGB values, standard deviations, and grid artifacts:

![Zoomed backgrounds](output/fig2_zoomed_backgrounds.png)

Each source also has a skewed class distribution. Source 1 contains predominantly circles, source 2 predominantly triangles, source 3 squares, and source 4 crosses. This mirrors real-world conditions: different contractors produce different plan types with different symbol vocabularies. Sources 5, 6, and 7 have balanced class distributions.

---

## 2. The Experiment

We train **one** small CNN on tiles from sources 1 through 4. The task is simple: classify each 128x128 tile as containing a circle, square, triangle, cross, or just background.

After training, we evaluate this single model on two kinds of test data:

**In-distribution test** -- randomly held-out tiles from the same 4 training sources. This simulates what happens when someone does a naive 80/10/10 random split on all available tiles without regard for which source document they came from.

**Out-of-distribution (OOD) tests** -- tiles from sources 5, 6, and 7, which the model has never seen during training. This simulates what happens when a new contractor's plans arrive in production.

Same model. Same weights. Only the test set changes.

---

## 3. The Result

![Reality check](output/fig3_reality_check.png)

| Test condition | Accuracy |
|---|---|
| Naive random split (in-distribution) | **88.3%** |
| Real-world: source 5 | 69.1% |
| Real-world: source 6 | 75.0% |
| Real-world: source 7 (unseen) | 66.4% |
| **Average real-world** | **70.2%** |
| **Metric inflation** | **+18.2pp** |

The naive split reports 88.3%. The model looks production-ready. But the moment it encounters documents from sources it has never trained on, accuracy drops by 18 percentage points. On the most alien source (source 7), accuracy is 66.4%. The reported metric was never measuring generalization. It was measuring the model's ability to recognize familiar source fingerprints.

---

## 4. Why It Happens

### The model learns source fingerprints as shortcuts

A t-SNE projection of the model's penultimate-layer feature vectors reveals the underlying mechanism. On the left, each dot is a tile colored by its source document. On the right, the same dots are colored by symbol class.

![t-SNE](output/fig6_tsne.png)

The features form tight, well-separated clusters by **source**, not by **class**. Tiles from the same document are grouped together regardless of which symbol they contain. The model has learned to identify each source's statistical fingerprint (background hue, noise texture, compression artifacts, grid spacing) and uses that fingerprint as a correlative shortcut to minimize its loss.

During training, source 1 tiles are predominantly circles and source 2 tiles are predominantly triangles. So the model learns: "warm yellow background = circle" and "blue-tinted noisy background = triangle." When the in-distribution test set contains tiles from these same sources, the shortcut works perfectly and the accuracy is inflated. When a genuinely unseen source arrives, the shortcut collapses.

### Grad-CAM confirms the failure mode

Grad-CAM visualizations show where the model focuses its attention for each prediction. On the left of each row, an in-distribution tile is correctly classified. The heatmap confirms the model attends to the symbol. On the right of each row, the same symbol class appears on an unseen-source tile, and the model misclassifies it. The same symbol is present and equally visible, but the unfamiliar source fingerprint causes the model to fail.

![Grad-CAM](output/fig7_gradcam.png)

Every left column is a correct prediction (green). Every right column is a misclassification (red). The model recognizes these symbols when they appear on backgrounds it has seen before. When the background changes, recognition fails.

### Per-class breakdown reveals the mechanism

The degradation is not uniform. On the unseen source (source 7), circle recall drops from 83% to 7%, and square recall drops from 89% to 3%. These are the classes that were each dominant in a single training source (circles in source 1, squares in source 3). The model associated them so strongly with their source's visual fingerprint that it essentially cannot identify them on a different background.

![Per-class comparison](output/fig4_per_class_comparison.png)

### Training curves show no warning

The training dynamics appear healthy. Loss decreases steadily, accuracy improves, and the validation curve (sampled from the same sources) closely tracks training. Nothing in the training process signals that the model will fail on new data. The problem is invisible until you evaluate on a genuinely separate source.

![Training curves](output/fig5_training_curves.png)

---

## 5. The Fix

**Split by source document, not by individual tile.**

Before tiling, partition at the parent-document level:

- **Training set:** all tiles from source documents A, B, C
- **Validation set:** all tiles from entirely different source documents D, E
- **Test set:** all tiles from yet another set of source documents F, G

If data is limited, at minimum ensure the test set comes from a completely separate source. Never randomly shuffle tiles from the same PDF into both training and test splits.

This is the only way to measure whether the model has learned to recognize symbols in general, rather than memorizing the visual signatures of specific documents.

---

## Reproduce

All random seeds are fixed and CUDA determinism is enforced (`torch.backends.cudnn.deterministic = True`). Running the pipeline twice produces byte-identical results.

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.11+.

```bash
uv sync
uv run python src/generate_data.py
uv run python src/train.py
uv run python src/visualize.py
```

For NVIDIA GPU acceleration (recommended, training is ~5x faster):

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 --reinstall
```

Lint:

```bash
uv run ruff check src/
uv run ruff format --check src/
```

Output figures and `results.json` are written to `output/`.
