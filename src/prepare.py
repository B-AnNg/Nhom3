from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.model_selection import train_test_split

from src.config import DEFAULT_CLASSES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_class_dirs(data_dir: Path) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = {}
    for p in sorted(data_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            label = p.parent.name.strip().lower()
            grouped.setdefault(label, []).append(p)
    return grouped


def prepare(
    data_dir: str | Path,
    output_dir: str | Path = ".",
    classes: str | list[str] = ",".join(DEFAULT_CLASSES),
    seed: int = 42,
) -> dict:
    src_root = Path(data_dir).resolve()
    out_root = Path(output_dir).resolve()
    (out_root / "data").mkdir(parents=True, exist_ok=True)

    discovered = discover_class_dirs(src_root)
    if not discovered:
        raise FileNotFoundError(f"Không tìm thấy ảnh hợp lệ trong: {src_root}")

    if isinstance(classes, str):
        target_classes = (
            sorted(discovered.keys())
            if classes.strip().lower() == "all"
            else [c.strip().lower() for c in classes.split(",") if c.strip()]
        )
    else:
        target_classes = [c.strip().lower() for c in classes]

    missing_cls = [c for c in target_classes if c not in discovered]
    if missing_cls:
        raise ValueError(f"Không tìm thấy các nhãn trong dataset: {missing_cls}")

    seen_hashes: set[str] = set()
    clean_rows: list[dict] = []
    damaged_skipped: list[str] = []
    duplicate_count = 0

    for label in target_classes:
        for img_path in discovered[label]:
            try:
                with Image.open(img_path) as im:
                    im = ImageOps.exif_transpose(im)
                    im.verify()
            except (UnidentifiedImageError, OSError, ValueError):
                damaged_skipped.append(str(img_path))
                continue

            digest = sha256_file(img_path)
            if digest in seen_hashes:
                duplicate_count += 1
                continue
            seen_hashes.add(digest)
            clean_rows.append({"path": str(img_path.resolve()), "label": label, "sha256": digest})

    df = pd.DataFrame(clean_rows)
    class_to_id = {c: idx for idx, c in enumerate(target_classes)}
    df["class_id"] = df["label"].map(class_to_id)

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )

    splits_df = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="validation"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )

    sig_payload = "|".join(f"{r.sha256}:{r.label}:{r.split}" for r in splits_df.itertuples())
    data_signature = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()
    splits_df["data_signature_sha256"] = data_signature
    splits_df.to_csv(out_root / "data" / "splits.csv", index=False, encoding="utf-8")

    info = {
        "n_classes": len(target_classes),
        "class_names": target_classes,
        "n_images": int(len(splits_df)),
        "split_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "exact_duplicate_removed": int(duplicate_count),
        "damaged_skipped": damaged_skipped,
        "seed": int(seed),
        "data_signature_sha256": data_signature,
    }
    (out_root / "data" / "data_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[prepare] Hoàn tất: {info['n_images']} ảnh sạch, {info['n_classes']} lớp, loại {duplicate_count} ảnh trùng.")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASSES))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.data_dir, args.output_dir, args.classes, args.seed)