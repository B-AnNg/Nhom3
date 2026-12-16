from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix

from src.config import model_slug
from src.experiment_data import read_experiment
from src.predict import Predictor


def _checkpoint_for_model(models_dir: Path, name: str) -> Path:
    if name == "MobileNetV2":
        return models_dir / "mobilenetv2_best.pt"
    if name == "MobileNet tinh chỉnh":
        return models_dir / "mobilenet_refined.pt"
    return models_dir / f"{model_slug(name)}.joblib"


def compare(project_dir: str | Path = ".") -> pd.DataFrame:
    root = Path(project_dir).resolve()
    outputs_dir = root / "outputs"
    models_dir = root / "models"
    cm_dir = outputs_dir / "confusion_matrices"
    rep_dir = outputs_dir / "classification_reports"
    pred_dir = outputs_dir / "predictions"
    err_dir = outputs_dir / "error_galleries"
    for d in (cm_dir, rep_dir, pred_dir, err_dir):
        d.mkdir(parents=True, exist_ok=True)

    df, info = read_experiment(root, require_images=True)
    sig = info["data_signature_sha256"]
    class_names: list[str] = info["class_names"]
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    y_true = test_df["class_id"].to_numpy(dtype=np.int64)

    parts = []
    for fname in ("results_classical.csv", "results_mobilenet.csv", "results_refined.csv"):
        p = outputs_dir / fname
        if p.is_file():
            parts.append(pd.read_csv(p))
    if not parts:
        raise FileNotFoundError("Chưa có bảng kết quả huấn luyện nào trong outputs/.")

    all_df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["model"], keep="last")
    all_df = all_df.sort_values(["val_f1_macro", "f1_macro"], ascending=[False, False]).reset_index(drop=True)
    all_df.to_csv(outputs_dir / "results_all.csv", index=False, encoding="utf-8")

    # Lưu best_model.json dựa trên Validation Macro F1
    best_row = all_df.iloc[0]
    best_ckpt = _checkpoint_for_model(models_dir, str(best_row["model"]))
    (models_dir / "best_model.json").write_text(
        json.dumps({
            "model": str(best_row["model"]),
            "checkpoint": str(best_ckpt.relative_to(root).as_posix()),
            "val_f1_macro": float(best_row["val_f1_macro"]),
            "data_signature_sha256": sig,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Sinh ma trận nhầm lẫn, classification report và lưới ảnh sai cho từng mô hình
    for name in all_df["model"].astype(str):
        slug = model_slug(name)
        ckpt = _checkpoint_for_model(models_dir, name)
        if not ckpt.is_file():
            continue
        predictor = Predictor(ckpt, sig, class_names)
        probs_mat = np.vstack([predictor.probabilities(p) for p in test_df["path"]])
        y_pred = probs_mat.argmax(axis=1)

        # Confusion matrix CSV & PNG
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
        cm_df.to_csv(cm_dir / f"{slug}.csv", encoding="utf-8")

        fig, ax = plt.subplots(figsize=(7.5, 6.2))
        im = ax.imshow(cm, cmap="Blues")
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.5 else "black", fontsize=8)
        ax.set_title(f"Ma trận nhầm lẫn — {name}")
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thực tế")
        plt.tight_layout()
        plt.savefig(cm_dir / f"{slug}.png", dpi=140)
        plt.close(fig)

        # Classification report
        rep = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
        pd.DataFrame(rep).transpose().to_csv(rep_dir / f"{slug}.csv", encoding="utf-8")

        # Lỗi dự đoán & lưới ảnh sai
        err_rows = []
        for idx, (yt, yp) in enumerate(zip(y_true, y_pred)):
            if yt != yp:
                order = np.argsort(-probs_mat[idx])[:3]
                top3_json = json.dumps(
                    [{"label": class_names[k], "score": float(probs_mat[idx, k])} for k in order],
                    ensure_ascii=False,
                )
                err_rows.append({
                    "path": test_df.loc[idx, "path"],
                    "label": class_names[yt],
                    "prediction": class_names[yp],
                    "confidence": float(probs_mat[idx, yp]),
                    "top3": top3_json,
                })
        err_df = pd.DataFrame(err_rows, columns=["path", "label", "prediction", "confidence", "top3"])
        err_df.to_csv(pred_dir / f"{slug}_test_errors.csv", index=False, encoding="utf-8")

        sample_errs = err_df.head(9)
        fig, axes = plt.subplots(3, 3, figsize=(8, 8))
        for cell_idx, ax in enumerate(axes.flat):
            ax.axis("off")
            if cell_idx < len(sample_errs):
                r = sample_errs.iloc[cell_idx]
                with Image.open(r["path"]) as im_err:
                    ax.imshow(ImageOps.exif_transpose(im_err).convert("RGB").resize((140, 140)))
                ax.set_title(f"Thật: {r['label']}\nĐoán: {r['prediction']} ({r['confidence']*100:.0f}%)", fontsize=8)
        plt.suptitle(f"Mẫu phân loại sai — {name}", fontsize=11)
        plt.tight_layout()
        plt.savefig(err_dir / f"{slug}.png", dpi=130)
        plt.close(fig)

    # Biểu đồ so sánh Accuracy & F1 Macro
    plot_df = all_df.sort_values("f1_macro", ascending=True)
    y_pos = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(10, max(4.5, len(plot_df) * 0.42)))
    ax.barh(y_pos - 0.18, plot_df["accuracy"] * 100, height=0.35, label="Accuracy (%)", color="#4c9f70")
    ax.barh(y_pos + 0.18, plot_df["f1_macro"] * 100, height=0.35, label="Macro F1 (%)", color="#2b5c8f")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"])
    ax.set_xlim(0, 105)
    ax.set_xlabel("Điểm đánh giá trên tập Test (%)")
    ax.set_title("So sánh hiệu năng các mô hình trên tập Test")
    ax.legend()
    plt.tight_layout()
    plt.savefig(outputs_dir / "comparison_accuracy_f1.png", dpi=150)
    plt.close(fig)

    # Biểu đồ thời gian huấn luyện
    t_df = all_df.sort_values("train_seconds", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(4.5, len(t_df) * 0.4)))
    ax.barh(t_df["model"], t_df["train_seconds"], color="#e07a5f")
    ax.set_xlabel("Thời gian huấn luyện (giây)")
    ax.set_title("So sánh thời gian huấn luyện và tối ưu")
    plt.tight_layout()
    plt.savefig(outputs_dir / "comparison_training_time.png", dpi=150)
    plt.close(fig)
    print("[evaluation] Đã tổng hợp bảng điểm, ma trận nhầm lẫn và lưới ảnh sai.")
    return all_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    compare(parser.parse_args().project_dir)