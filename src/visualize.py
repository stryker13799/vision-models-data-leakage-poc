import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    DATA_DIR,
    METADATA_CSV,
    NUM_CLASSES,
    OUTPUT_DIR,
    SOURCE_FINGERPRINTS,
    TRAIN_SOURCES,
    UNSEEN_SOURCE,
)
from train import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    SmallCNN,
    TileDataset,
    extract_all_features,
)


def _load_model(device: torch.device) -> SmallCNN:
    model = SmallCNN(NUM_CLASSES).to(device)
    model.load_state_dict(
        torch.load(OUTPUT_DIR / "model.pt", map_location=device, weights_only=True)
    )
    model.eval()
    return model


def plot_source_fingerprints(all_df: pd.DataFrame) -> None:
    sources = list(SOURCE_FINGERPRINTS.keys())
    n = len(sources)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.5 * rows))
    axes = axes.flatten()
    fig.suptitle(
        "Each synthetic source document has a unique statistical fingerprint\n"
        "(background color, noise level, line weight, JPEG quality, grid pattern)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    for idx, source_id in enumerate(sources):
        ax = axes[idx]
        source_tiles = all_df[all_df["source_id"] == source_id]
        symbol_tiles = source_tiles[source_tiles["label"] != "background"]
        sample = symbol_tiles.iloc[0] if len(symbol_tiles) > 0 else source_tiles.iloc[0]
        img = Image.open(DATA_DIR / sample["path"])
        ax.imshow(img)

        fp = SOURCE_FINGERPRINTS[source_id]
        if source_id in TRAIN_SOURCES:
            role = "TRAIN"
            border_color = "#2196F3"
        elif source_id == UNSEEN_SOURCE:
            role = "UNSEEN"
            border_color = "#F44336"
        else:
            role = "OOD TEST"
            border_color = "#FF9800"

        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)

        ax.set_title(
            f"{source_id} [{role}]\n"
            f"bg={fp['background_rgb']}  noise={fp['noise_sigma']}\n"
            f"line_w={fp['line_weight']}  jpeg_q={fp['jpeg_quality']}  grid={fp['grid_spacing']}",
            fontsize=8,
            color=border_color,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig1_source_fingerprints.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig1_source_fingerprints.png")


def plot_zoomed_backgrounds(all_df: pd.DataFrame) -> None:
    sources = list(SOURCE_FINGERPRINTS.keys())
    n = len(sources)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.5 * rows))
    axes = axes.flatten()
    fig.suptitle(
        "Zoomed 64x64 background crops showing noise, compression artifacts, and grid patterns\n"
        "These subtle differences are invisible to humans but not to neural networks",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )

    for idx, source_id in enumerate(sources):
        ax = axes[idx]
        bg_tiles = all_df[(all_df["source_id"] == source_id) & (all_df["label"] == "background")]
        sample = (
            bg_tiles.iloc[0]
            if len(bg_tiles) > 0
            else all_df[all_df["source_id"] == source_id].iloc[0]
        )
        img = np.array(Image.open(DATA_DIR / sample["path"]))
        crop = img[32:96, 32:96]
        ax.imshow(crop, interpolation="nearest")
        ax.set_title(
            f"{source_id}\n"
            f"mean=({crop[:, :, 0].mean():.1f}, {crop[:, :, 1].mean():.1f}, {crop[:, :, 2].mean():.1f})  "
            f"std={crop.std():.1f}",
            fontsize=8,
        )
        ax.axis("off")

    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig2_zoomed_backgrounds.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig2_zoomed_backgrounds.png")


def plot_reality_check(results: dict) -> None:
    in_dist_acc = results["in_distribution"]["test_accuracy"]
    ood_results = results["out_of_distribution"]

    labels_list: list[str] = []
    values: list[float] = []
    colors: list[str] = []

    labels_list.append("Naive split\n(in-distribution)")
    values.append(in_dist_acc)
    colors.append("#2196F3")

    for src in sorted(ood_results.keys()):
        acc = ood_results[src]["test_accuracy"]
        labels_list.append(f"Real-world\n({src})")
        values.append(acc)
        colors.append("#F44336" if src == UNSEEN_SOURCE else "#FF9800")

    labels_list.append("Avg real-world")
    values.append(results["avg_ood_accuracy"])
    colors.append("#B71C1C")

    _fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(values))
    bars = ax.bar(x, values, color=colors, width=0.6, edgecolor="white", linewidth=1.5)

    for bar, val in zip(bars, values, strict=True):
        ax.annotate(
            f"{val:.1%}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
        )

    ax.axhline(y=in_dist_acc, color="#2196F3", linestyle="--", alpha=0.4, linewidth=1)
    ax.annotate(
        f"  reported: {in_dist_acc:.1%}",
        xy=(len(values) - 1, in_dist_acc),
        fontsize=9,
        color="#2196F3",
        alpha=0.7,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels_list, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(
        "Same model, same training. Only the test set changes.\n"
        "Blue = what the naive split reports.  Orange/Red = what actually happens on new data.",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig3_reality_check.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig3_reality_check.png")


def plot_per_class_comparison(results: dict) -> None:
    in_dist = results["in_distribution"]["classification_report"]

    worst_src = min(
        results["out_of_distribution"],
        key=lambda s: results["out_of_distribution"][s]["test_accuracy"],
    )
    ood_report = results["out_of_distribution"][worst_src]["classification_report"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f"Per-Class Metrics: In-distribution vs Worst OOD source ({worst_src})",
        fontsize=14,
        fontweight="bold",
    )

    for metric_idx, metric in enumerate(["precision", "recall", "f1-score"]):
        ax = axes[metric_idx]
        in_vals = [in_dist.get(c, {}).get(metric, 0) for c in CLASS_NAMES]
        ood_vals = [ood_report.get(c, {}).get(metric, 0) for c in CLASS_NAMES]

        x_pos = np.arange(len(CLASS_NAMES))
        width = 0.35
        ax.bar(x_pos - width / 2, in_vals, width, label="In-distribution", color="#2196F3")
        ax.bar(x_pos + width / 2, ood_vals, width, label=f"OOD ({worst_src})", color="#F44336")
        ax.set_title(metric.capitalize(), fontsize=12, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig4_per_class_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig4_per_class_comparison.png")


def plot_training_curves(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Curves (model trained on sources 1-4)", fontsize=14, fontweight="bold")

    history = results["history"]
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], color="#2196F3", linestyle="-", label="Train")
    axes[0].plot(
        epochs, history["val_loss"], color="#FF9800", linestyle="--", label="Val (in-dist)"
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], color="#2196F3", linestyle="-", label="Train")
    axes[1].plot(epochs, history["val_acc"], color="#FF9800", linestyle="--", label="Val (in-dist)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig5_training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig5_training_curves.png")


def plot_tsne(df: pd.DataFrame, unseen_df: pd.DataFrame) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(device)

    all_df = pd.concat([df, unseen_df], ignore_index=True)
    loader = DataLoader(TileDataset(all_df), batch_size=BATCH_SIZE, shuffle=False)
    features, labels = extract_all_features(model, loader, device)

    source_ids = all_df["source_id"].values
    source_names = sorted(all_df["source_id"].unique())
    source_to_int = {s: i for i, s in enumerate(source_names)}
    source_ints = np.array([source_to_int[s] for s in source_ids])

    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings = tsne.fit_transform(features)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        "t-SNE of learned features: the model clusters by SOURCE, not by SYMBOL CLASS\n"
        "This proves the model learned source-level fingerprints as shortcuts",
        fontsize=13,
        fontweight="bold",
    )

    scatter1 = axes[0].scatter(
        embeddings[:, 0],
        embeddings[:, 1],
        c=source_ints,
        cmap="tab10",
        alpha=0.6,
        s=8,
    )
    axes[0].set_title("Colored by Source Document", fontsize=12)
    axes[0].legend(
        handles=scatter1.legend_elements(num=len(source_names))[0],
        labels=source_names,
        loc="best",
        fontsize=7,
    )
    axes[0].axis("off")

    unique_labels = sorted(set(labels))
    cmap = plt.cm.Set1
    norm_max = max(unique_labels) if max(unique_labels) > 0 else 1
    for ul in unique_labels:
        mask = labels == ul
        axes[1].scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            c=[cmap(ul / norm_max)],
            alpha=0.6,
            s=8,
            label=CLASS_NAMES[ul],
        )
    axes[1].set_title("Colored by Symbol Class", fontsize=12)
    axes[1].legend(loc="best", fontsize=8)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig6_tsne.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig6_tsne.png")


def _compute_gradcam(
    model: SmallCNN,
    input_tensor: torch.Tensor,
    target_class: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    inp = input_tensor.unsqueeze(0).to(device).requires_grad_(True)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = model.features[10]

    def fwd_hook(m: torch.nn.Module, i: tuple, o: torch.Tensor) -> None:
        activations.append(o.detach())

    def bwd_hook(m: torch.nn.Module, gi: tuple, go: tuple) -> None:
        gradients.append(go[0].detach())

    fh = target_layer.register_forward_hook(fwd_hook)
    bh = target_layer.register_full_backward_hook(bwd_hook)

    output = model(inp)
    model.zero_grad()
    one_hot = torch.zeros_like(output)
    one_hot[0, target_class] = 1.0
    output.backward(gradient=one_hot)

    fh.remove()
    bh.remove()

    act = activations[0].squeeze(0)
    grad = gradients[0].squeeze(0)
    weights = grad.mean(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * act).sum(dim=0))
    if cam.max() > 0:
        cam = cam / cam.max()

    cam_np = cam.cpu().numpy()
    h, w = input_tensor.shape[1], input_tensor.shape[2]
    cam_resized = (
        np.array(Image.fromarray((cam_np * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR))
        / 255.0
    )
    return cam_resized


def _find_best_tile(
    model: SmallCNN,
    tile_df: pd.DataFrame,
    target_class: int,
    want_correct: bool,
    device: torch.device,
) -> tuple[np.ndarray, torch.Tensor, str] | None:
    """Scan tiles to find one where the model predicts correctly or incorrectly as needed."""
    for _, row in tile_df.iterrows():
        img = np.array(Image.open(DATA_DIR / row["path"]).convert("RGB"))
        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        with torch.no_grad():
            pred_idx = model(tensor.unsqueeze(0).to(device)).argmax(1).item()
        is_correct = pred_idx == target_class
        if is_correct == want_correct:
            return img, tensor, CLASS_NAMES[pred_idx]
    return None


def plot_gradcam(df: pd.DataFrame, unseen_df: pd.DataFrame) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(device)

    symbols_to_show = ["circle", "square", "triangle", "cross"]

    pairs: list[tuple[str, np.ndarray, torch.Tensor, str, np.ndarray, torch.Tensor, str]] = []
    for symbol_name in symbols_to_show:
        target_idx = CLASS_TO_IDX[symbol_name]

        in_dist = df[(df["label"] == symbol_name) & (df["source_id"].isin(TRAIN_SOURCES))]
        unseen = unseen_df[unseen_df["label"] == symbol_name]

        in_result = _find_best_tile(model, in_dist, target_idx, True, device)
        un_result = _find_best_tile(model, unseen, target_idx, False, device)

        if in_result is not None and un_result is not None:
            pairs.append(
                (
                    symbol_name,
                    in_result[0],
                    in_result[1],
                    in_result[2],
                    un_result[0],
                    un_result[1],
                    un_result[2],
                )
            )

    if len(pairs) == 0:
        print("Skipping Grad-CAM: no suitable pairs found")
        return

    n_rows = len(pairs)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 4 * n_rows))
    if n_rows == 1:
        axes = [axes]

    fig.suptitle(
        "Grad-CAM: where does the model focus its attention?\n"
        "Left pair: in-distribution (correctly classified)    "
        "Right pair: unseen source (misclassified)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )

    col_titles = [
        "In-dist tile (correct)",
        "Grad-CAM (in-dist)",
        "Unseen tile (wrong)",
        "Grad-CAM (unseen)",
    ]
    for c, title in enumerate(col_titles):
        axes[0][c].set_title(title, fontsize=11, fontweight="bold")

    jet_cmap = LinearSegmentedColormap.from_list(
        "jet_custom", ["blue", "cyan", "green", "yellow", "red"]
    )

    for row, (symbol_name, in_img, in_t, in_pred, un_img, un_t, un_pred) in enumerate(pairs):
        target_idx = CLASS_TO_IDX[symbol_name]

        in_cam = _compute_gradcam(model, in_t, target_idx, device)
        un_cam = _compute_gradcam(model, un_t, target_idx, device)

        axes[row][0].imshow(in_img)
        axes[row][0].set_ylabel(f"True: {symbol_name}", fontsize=11, fontweight="bold")
        axes[row][0].set_xlabel(f"pred: {in_pred}", fontsize=10, color="#2e7d32", fontweight="bold")

        axes[row][1].imshow(in_img)
        axes[row][1].imshow(in_cam, cmap=jet_cmap, alpha=0.5)
        axes[row][1].set_xlabel(f"pred: {in_pred}", fontsize=10, color="#2e7d32", fontweight="bold")

        axes[row][2].imshow(un_img)
        axes[row][2].set_xlabel(f"pred: {un_pred}", fontsize=10, color="#c62828", fontweight="bold")

        axes[row][3].imshow(un_img)
        axes[row][3].imshow(un_cam, cmap=jet_cmap, alpha=0.5)
        axes[row][3].set_xlabel(f"pred: {un_pred}", fontsize=10, color="#c62828", fontweight="bold")

        for c in range(4):
            axes[row][c].set_xticks([])
            axes[row][c].set_yticks([])

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig7_gradcam.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved fig7_gradcam.png ({len(pairs)} rows)")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(METADATA_CSV)
    unseen_df = pd.read_csv(DATA_DIR / "metadata_unseen.csv")

    results_path = OUTPUT_DIR / "results.json"
    with open(results_path) as f:
        results = json.load(f)

    all_df = pd.concat([df, unseen_df], ignore_index=True)

    plot_source_fingerprints(all_df)
    plot_zoomed_backgrounds(all_df)
    plot_reality_check(results)
    plot_per_class_comparison(results)
    plot_training_curves(results)
    plot_tsne(df, unseen_df)
    plot_gradcam(df, unseen_df)

    print(f"\nAll figures saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
