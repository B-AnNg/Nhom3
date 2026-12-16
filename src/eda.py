from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.experiment_data import read_experiment


def make_eda(project_dir: str | Path = ".") -> None:
    root = Path(project_dir).resolve()
    eda_dir = root / "outputs" / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    df, info = read_experiment(root, require_images=True)
    class_names: list[str] = info["class_names"]
    seed: int = int(info.get("seed", 42))

    # 1. Thu thập kích thước ảnh & tính histogram RGB/HSV trung bình trên tập Train
    meta_rows = []
    rgb_acc = np.zeros((3, 32), dtype=np.float64)
    hsv_acc = np.zeros((3, 32), dtype=np.float64)
    train_count = 0

    for row in df.itertuples():
        with Image.open(row.path) as raw_im:
            fmt = raw_im.format or "RGB"
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
            w, h = im.size
            meta_rows.append({
                "path": row.path,
                "label": row.label,
                "split": row.split,
                "width": w,
                "height": h,
                "aspect_ratio": round(w / max(h, 1), 4),
                "format": fmt,
            })
            if row.split == "train":
                arr = np.asarray(im.resize((64, 64)), dtype=np.uint8)
                hsv_arr = np.asarray(im.resize((64, 64)).convert("HSV"), dtype=np.uint8)
                for ch in range(3):
                    rgb_acc[ch] += np.histogram(arr[:, :, ch], bins=32, range=(0, 256))[0]
                    hsv_acc[ch] += np.histogram(hsv_arr[:, :, ch], bins=32, range=(0, 256))[0]
                train_count += 1

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(eda_dir / "image_metadata.csv", index=False, encoding="utf-8")

    # 2. Biểu đồ phân bố ảnh theo nhãn và tập
    ct = pd.crosstab(df["label"], df["split"]).reindex(class_names).fillna(0)
    for sp in ("train", "validation", "test"):
        if sp not in ct.columns:
            ct[sp] = 0
    ct = ct[["train", "validation", "test"]]
    ax = ct.plot(kind="bar", stacked=True, figsize=(11, 5), color=["#2b5c8f", "#4c9f70", "#e07a5f"])
    ax.set_title("Phân bố số lượng ảnh theo nhãn và tập dữ liệu (70 / 15 / 15)")
    ax.set_xlabel("Nhãn Kaggle")
    ax.set_ylabel("Số lượng ảnh")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(eda_dir / "class_counts.png", dpi=150)
    plt.close()

    # 3. Lưới ảnh mẫu (3 ảnh/lớp từ tập Train)
    rng = np.random.default_rng(seed)
    n_cls = len(class_names)
    fig, axes = plt.subplots(n_cls, 3, figsize=(7.5, max(3.0, n_cls * 2.1)))
    if n_cls == 1:
        axes = np.expand_dims(axes, axis=0)
    train_df = df[df["split"] == "train"]
    for r_idx, cls in enumerate(class_names):
        cls_paths = train_df[train_df["label"] == cls]["path"].tolist()
        chosen = rng.choice(cls_paths, size=min(3, len(cls_paths)), replace=False) if cls_paths else []
        for c_idx in range(3):
            ax_cell = axes[r_idx, c_idx]
            ax_cell.axis("off")
            if c_idx < len(chosen):
                with Image.open(chosen[c_idx]) as im:
                    ax_cell.imshow(ImageOps.exif_transpose(im).convert("RGB").resize((128, 128)))
            if c_idx == 0:
                ax_cell.set_title(cls, loc="left", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(eda_dir / "sample_grid.png", dpi=140)
    plt.close(fig)

    # 4. Biểu đồ phân bố kích thước ảnh
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.scatter(meta_df["width"], meta_df["height"], alpha=0.35, s=14, color="#2b5c8f")
    ax1.set_title("Phân bố chiều rộng × chiều cao (pixel)")
    ax1.set_xlabel("Chiều rộng (px)")
    ax1.set_ylabel("Chiều cao (px)")
    ax2.hist(meta_df["aspect_ratio"].clip(upper=3.0), bins=30, color="#4c9f70", edgecolor="white")
    ax2.set_title("Phân bố tỷ lệ khung hình (Rộng / Cao)")
    ax2.set_xlabel("Tỷ lệ khung hình")
    ax2.set_ylabel("Số lượng ảnh")
    plt.tight_layout()
    plt.savefig(eda_dir / "image_sizes.png", dpi=150)
    plt.close(fig)

    # 5. Biểu đồ phân bố màu RGB & HSV
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    bins_x = np.arange(32)
    for ch, name, color in [(0, "Red", "#d62828"), (1, "Green", "#2a9d8f"), (2, "Blue", "#1d3557")]:
        vals = rgb_acc[ch] / max(train_count * 4096, 1)
        ax1.plot(bins_x, vals, label=name, color=color, linewidth=2)
    ax1.set_title("Phân bố không gian màu RGB (tập Train)")
    ax1.set_xlabel("Bin cường độ (0–31)")
    ax1.set_ylabel("Tần suất chuẩn hóa")
    ax1.legend()

    for ch, name, color in [(0, "Hue", "#e76f51"), (1, "Saturation", "#2a9d8f"), (2, "Value", "#264653")]:
        vals = hsv_acc[ch] / max(train_count * 4096, 1)
        ax2.plot(bins_x, vals, label=name, color=color, linewidth=2)
    ax2.set_title("Phân bố không gian màu HSV (tập Train)")
    ax2.set_xlabel("Bin cường độ (0–31)")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(eda_dir / "rgb_hsv_histograms.png", dpi=150)
    plt.close(fig)
    print("[eda] Đã xuất 4 biểu đồ EDA và image_metadata.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    make_eda(parser.parse_args().project_dir)