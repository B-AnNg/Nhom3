from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.config import CNN_IMAGE_SIZE
from src.experiment_data import read_experiment


class FruitImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: transforms.Compose) -> None:
        self.paths = df["path"].tolist()
        self.labels = df["class_id"].to_numpy(dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        return self.transform(rgb), int(self.labels[idx])


def _run_epoch(model, loader, criterion, optimizer, device, is_train: bool):
    model.train(is_train)
    total_loss = 0.0
    all_preds, all_targets = [], []
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if is_train:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(y.cpu().numpy())
    n = max(len(loader.dataset), 1)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    return total_loss / n, float(f1_score(y_true, y_pred, average="macro", zero_division=0)), y_true, y_pred


def train(
    project_dir: str | Path = ".",
    epochs: int = 10,
    fine_tune_epochs: int = 5,
    batch_size: int = 24,
    workers: int = 0,
) -> pd.DataFrame:
    torch.set_num_threads(int(os.environ.get("FRUIT_TORCH_THREADS", "4")))
    root = Path(project_dir).resolve()
    models_dir = root / "models"
    outputs_dir = root / "outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df, info = read_experiment(root, require_images=True)
    sig = info["data_signature_sha256"]
    seed = int(info.get("seed", 42))
    class_names: list[str] = info["class_names"]
    torch.manual_seed(seed)

    train_tf = transforms.Compose([
        transforms.Resize(CNN_IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(CNN_IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(FruitImageDataset(df[df["split"] == "train"], train_tf),
                              batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(FruitImageDataset(df[df["split"] == "validation"], eval_tf),
                            batch_size=batch_size, shuffle=False, num_workers=workers)
    test_loader = DataLoader(FruitImageDataset(df[df["split"] == "test"], eval_tf),
                             batch_size=batch_size, shuffle=False, num_workers=workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(class_names))
    net.to(device)

    criterion = nn.CrossEntropyLoss()
    history = []
    best_val_f1 = -1.0
    best_weights = copy.deepcopy(net.state_dict())
    t0 = time.perf_counter()

    # Giai đoạn 1: Đóng băng backbone, huấn luyện lớp đầu phân loại
    for p in net.features.parameters():
        p.requires_grad = False
    opt_head = torch.optim.AdamW(net.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(1, epochs + 1):
        tr_loss, tr_f1, _, _ = _run_epoch(net, train_loader, criterion, opt_head, device, True)
        va_loss, va_f1, _, _ = _run_epoch(net, val_loader, criterion, opt_head, device, False)
        history.append({"stage": "frozen_head", "epoch": ep, "train_loss": tr_loss,
                        "val_loss": va_loss, "train_f1_macro": tr_f1, "val_f1_macro": va_f1})
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_weights = copy.deepcopy(net.state_dict())
        print(f"[MobileNetV2 Head {ep}/{epochs}] Val F1: {va_f1:.4f}")

    # Giai đoạn 2: Mở khóa fine-tune 3 block cuối với lr nhỏ hơn 100 lần
    for block in net.features[-3:]:
        for p in block.parameters():
            p.requires_grad = True
    opt_ft = torch.optim.AdamW(filter(lambda p: p.requires_grad, net.parameters()), lr=1e-5, weight_decay=1e-4)
    for ep in range(1, fine_tune_epochs + 1):
        tr_loss, tr_f1, _, _ = _run_epoch(net, train_loader, criterion, opt_ft, device, True)
        va_loss, va_f1, _, _ = _run_epoch(net, val_loader, criterion, opt_ft, device, False)
        history.append({"stage": "fine_tune", "epoch": ep, "train_loss": tr_loss,
                        "val_loss": va_loss, "train_f1_macro": tr_f1, "val_f1_macro": va_f1})
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_weights = copy.deepcopy(net.state_dict())
        print(f"[MobileNetV2 FineTune {ep}/{fine_tune_epochs}] Val F1: {va_f1:.4f}")

    elapsed = time.perf_counter() - t0
    net.load_state_dict(best_weights)
    torch.save(
        {
            "state_dict": best_weights,
            "class_names": class_names,
            "dataset_signature_sha256": sig,
            "val_f1_macro": best_val_f1,
        },
        models_dir / "mobilenetv2_best.pt",
    )

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(outputs_dir / "mobilenetv2_training_history.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    steps = np.arange(1, len(hist_df) + 1)
    ax1.plot(steps, hist_df["train_loss"], label="Train Loss")
    ax1.plot(steps, hist_df["val_loss"], label="Val Loss")
    ax1.set_title("MobileNetV2 — Hàm mất mát (Loss)")
    ax1.legend()
    ax2.plot(steps, hist_df["train_f1_macro"], label="Train Macro F1")
    ax2.plot(steps, hist_df["val_f1_macro"], label="Val Macro F1")
    ax2.set_title("MobileNetV2 — Macro F1 theo Epoch")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(outputs_dir / "mobilenetv2_curves.png", dpi=150)
    plt.close(fig)

    _, _, y_test, test_pred = _run_epoch(net, test_loader, criterion, opt_ft, device, False)
    row = {
        "model": "MobileNetV2",
        "family": "deep_learning",
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision_macro": float(precision_score(y_test, test_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, test_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_test, test_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, test_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, test_pred, average="weighted", zero_division=0)),
        "val_f1_macro": best_val_f1,
        "cv_f1_macro": np.nan,
        "train_seconds": round(elapsed, 3),
        "params": json.dumps({"epochs": epochs, "fine_tune_epochs": fine_tune_epochs, "lr_ft": 1e-5}),
        "data_signature_sha256": sig,
    }
    res_df = pd.DataFrame([row])
    res_df.to_csv(outputs_dir / "results_mobilenet.csv", index=False, encoding="utf-8")
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    train(args.project_dir, args.epochs, args.fine_tune_epochs, args.batch_size, args.workers)