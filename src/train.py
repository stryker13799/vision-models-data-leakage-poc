import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from config import (
    BATCH_SIZE,
    DATA_DIR,
    LEARNING_RATE,
    METADATA_CSV,
    NUM_CLASSES,
    NUM_EPOCHS,
    OUTPUT_DIR,
    RANDOM_SEED,
    SYMBOL_CLASSES,
    TRAIN_SOURCES,
    UNSEEN_SOURCE,
)

CLASS_NAMES: list[str] = [*SYMBOL_CLASSES, "background"]
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}


class TileDataset(Dataset):
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img = Image.open(DATA_DIR / row["path"]).convert("RGB")
        tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        label = CLASS_TO_IDX[row["label"]]
        return tensor, label


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.classifier(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return x.view(x.size(0), -1)


def train_one_epoch(
    model: SmallCNN,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: SmallCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def get_predictions(
    model: SmallCNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int]]:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())

    return all_labels, all_preds


@torch.no_grad()
def extract_all_features(
    model: SmallCNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_features: list[np.ndarray] = []
    all_labels: list[int] = []

    for images, labels in loader:
        images = images.to(device)
        feats = model.extract_features(images).cpu().numpy()
        all_features.append(feats)
        all_labels.extend(labels.tolist())

    return np.concatenate(all_features, axis=0), np.array(all_labels)


def evaluate_test_set(
    model: SmallCNN,
    test_df: pd.DataFrame,
    device: torch.device,
    label: str,
) -> dict:
    loader = DataLoader(TileDataset(test_df), batch_size=BATCH_SIZE, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    test_loss, test_acc = evaluate(model, loader, criterion, device)
    true_labels, pred_labels = get_predictions(model, loader, device)
    report = classification_report(
        true_labels,
        pred_labels,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    print(f"\n  [{label}]  Accuracy: {test_acc:.4f}  ({len(test_df)} tiles)")
    print(
        classification_report(
            true_labels,
            pred_labels,
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    return {
        "label": label,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "classification_report": report,
        "n_tiles": len(test_df),
    }


def main() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(METADATA_CSV)
    unseen_df = pd.read_csv(DATA_DIR / "metadata_unseen.csv")

    train_pool = df[df["source_id"].isin(TRAIN_SOURCES)]
    train_pool = train_pool.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    n_train = int(len(train_pool) * 0.80)
    n_val = int(len(train_pool) * 0.10)

    train_df = train_pool.iloc[:n_train]
    val_df = train_pool.iloc[n_train : n_train + n_val]
    in_dist_test_df = train_pool.iloc[n_train + n_val :]

    ood_sources = sorted(set(df["source_id"].unique()) - set(TRAIN_SOURCES))
    ood_test_dfs: dict[str, pd.DataFrame] = {}
    for src in ood_sources:
        ood_test_dfs[src] = df[df["source_id"] == src]
    ood_test_dfs[UNSEEN_SOURCE] = unseen_df

    print(f"\n{'=' * 60}")
    print("ONE model trained on sources 1-4, evaluated on multiple test sets")
    print(f"{'=' * 60}")
    print(f"  Train:          {len(train_df)} tiles (from {TRAIN_SOURCES})")
    print(f"  Validation:     {len(val_df)} tiles (from same sources)")
    print(f"  In-dist test:   {len(in_dist_test_df)} tiles (held-out from same sources)")
    for src, ood_df in ood_test_dfs.items():
        print(f"  OOD test ({src}): {len(ood_df)} tiles (completely unseen)")
    print(f"{'=' * 60}")

    g = torch.Generator()
    g.manual_seed(RANDOM_SEED)
    train_loader = DataLoader(
        TileDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, generator=g
    )
    val_loader = DataLoader(TileDataset(val_df), batch_size=BATCH_SIZE, shuffle=False)

    model = SmallCNN(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")
    best_state: dict | None = None
    best_epoch = 0

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            print(
                f"  Epoch {epoch + 1:2d}/{NUM_EPOCHS}"
                f"  train_loss={train_loss:.4f}  train_acc={train_acc:.3f}"
                f"  val_loss={val_loss:.4f}  val_acc={val_acc:.3f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  Restored best checkpoint from epoch {best_epoch} (val_loss={best_val_loss:.4f})")

    torch.save(model.state_dict(), OUTPUT_DIR / "model.pt")

    print(f"\n{'=' * 60}")
    print("EVALUATION: Same model, different test sets")
    print(f"{'=' * 60}")

    in_dist_results = evaluate_test_set(
        model,
        in_dist_test_df,
        device,
        "In-distribution (naive split metric)",
    )

    ood_results: dict[str, dict] = {}
    for src, ood_df in ood_test_dfs.items():
        ood_results[src] = evaluate_test_set(model, ood_df, device, f"Out-of-distribution ({src})")

    ood_accs = [r["test_accuracy"] for r in ood_results.values()]
    avg_ood_acc = sum(ood_accs) / len(ood_accs)

    all_results = {
        "history": history,
        "best_epoch": best_epoch,
        "in_distribution": in_dist_results,
        "out_of_distribution": ood_results,
        "avg_ood_accuracy": avg_ood_acc,
    }

    results_path = OUTPUT_DIR / "results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to {results_path}")
    print(f"\n{'=' * 60}")
    print("SUMMARY: Same model, same training, only the test set changes")
    print(f"{'=' * 60}")
    print(f"  'Naive split' accuracy (in-distribution):    {in_dist_results['test_accuracy']:.1%}")
    for src, r in ood_results.items():
        print(f"  Real-world accuracy ({src}):          {r['test_accuracy']:.1%}")
    print(f"  Average real-world accuracy:                 {avg_ood_acc:.1%}")
    print(f"{'=' * 60}")
    print(f"  The naive split reports {in_dist_results['test_accuracy']:.1%}.")
    print(f"  Real-world average is {avg_ood_acc:.1%}.")
    delta = in_dist_results["test_accuracy"] - avg_ood_acc
    print(f"  Metric inflation from data leakage: +{delta:.1%}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
