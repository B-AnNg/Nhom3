from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torchvision import models, transforms

from src.config import CNN_IMAGE_SIZE
from src.experiment_data import read_experiment


def _tta_probs(net: nn.Module, paths: list[str], tf_orig, tf_flip, device) -> np.ndarray:
    net.eval()
    out = []
    with torch.no_grad():
        for p in paths:
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            x1 = tf_orig(rgb).unsqueeze(0).to(device)
            x2 = tf_flip(rgb).unsqueeze(0).to(device)
            p1 = torch.softmax(net(x1), dim=1)
            p2 = torch.softmax(net(x2), dim=1)
            out.append(((p1 + p2) * 0.5).squeeze(0).cpu().numpy())
    return np.vstack(out)


def improvement(
    project_dir: str | Path = ".",
    batch_size: int = 12,
    workers: int = 0,
    use_v3: bool = True,
) -> pd.DataFrame:
    del batch_size, workers, use_v3
    root = Path(project_dir).resolve()
    models_dir = root / "models"
    outputs_dir = root / "outputs"
    base_ckpt = models_dir / "mobilenetv2_best.pt"
    if not base_ckpt.is_file():
        return pd.DataFrame()

    t0 = time.perf_counter()
    df, info = read_experiment(root, require_images=True)
    sig = info["data_signature_sha256"]
    class_names: list[str] = info["class_names"]

    payload = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = models.mobilenet_v2(weights=None)
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(class_names))
    net.load_state_dict(payload["state_dict"])
    net.to(device)

    tf_orig = transforms.Compose([
        transforms.Resize(CNN_IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_flip = transforms.Compose([
        transforms.Resize(CNN_IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_df = df[df["split"] == "validation"]
    test_df = df[df["split"] == "test"]
    val_probs = _tta_probs(net, val_df["path"].tolist(), tf_orig, tf_flip, device)
    y_val = val_df["class_id"].to_numpy(dtype=np.int64)
    val_pred = val_probs.argmax(axis=1)
    val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))

    # Chọn ngưỡng tin cậy trên Validation để đánh dấu các ca cần kiểm tra thủ công
    val_conf = val_probs.max(axis=1)
    best_thresh = 0.55
    for cand in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        accepted = val_conf >= cand
        if accepted.mean() >= 0.80:
            best_thresh = cand

    torch.save(
        {
            "state_dict": payload["state_dict"],
            "class_names": class_names,
            "dataset_signature_sha256": sig,
            "val_f1_macro": val_f1,
            "threshold": best_thresh,
            "use_tta": True,
        },
        models_dir / "mobilenet_refined.pt",
    )

    test_probs = _tta_probs(net, test_df["path"].tolist(), tf_orig, tf_flip, device)
    y_test = test_df["class_id"].to_numpy(dtype=np.int64)
    test_pred = test_probs.argmax(axis=1)
    accepted_test = int((test_probs.max(axis=1) >= best_thresh).sum())
    elapsed = time.perf_counter() - t0

    (outputs_dir / "improvement.json").write_text(
        json.dumps({
            "strategy": "Horizontal-Flip TTA + Validation Confidence Thresholding",
            "selected_threshold": best_thresh,
            "val_f1_macro": val_f1,
            "test_accepted_samples": accepted_test,
            "test_total_samples": int(len(y_test)),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    res_df = pd.DataFrame([{
        "model": "MobileNet tinh chỉnh",
        "family": "deep_learning",
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision_macro": float(precision_score(y_test, test_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, test_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_test, test_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, test_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, test_pred, average="weighted", zero_division=0)),
        "val_f1_macro": val_f1,
        "cv_f1_macro": np.nan,
        "train_seconds": round(elapsed, 3),
        "params": json.dumps({"tta": "horizontal_flip", "threshold": best_thresh}),
        "data_signature_sha256": sig,
    }])
    res_df.to_csv(outputs_dir / "results_refined.csv", index=False, encoding="utf-8")
    return res_df