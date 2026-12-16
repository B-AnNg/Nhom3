from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.shared import Inches
import pandas as pd

from src.config import model_slug
from src.experiment_data import read_experiment


def make_report(project_dir: str | Path = ".") -> Path:
    root = Path(project_dir).resolve()
    outputs_dir = root / "outputs"
    _, info = read_experiment(root)
    results = pd.read_csv(outputs_dir / "results_all.csv")

    doc = Document()
    doc.add_heading("BÁO CÁO THỰC NGHIỆM CHƯƠNG 3 & CHƯƠNG 4 — NHÓM 3", level=0)
    doc.add_paragraph(
        f"Dữ liệu: {info['n_images']} ảnh sạch thuộc {info['n_classes']} lớp "
        f"(Train: {info['split_counts']['train']}, Val: {info['split_counts']['validation']}, "
        f"Test: {info['split_counts']['test']}, Seed: {info['seed']})."
    )

    doc.add_heading("1. Bảng kết quả đối chứng trên tập Test", level=1)
    cols = ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "val_f1_macro", "train_seconds"]
    table = doc.add_table(rows=1, cols=len(cols))
    table.style = "Table Grid"
    for idx, c in enumerate(cols):
        table.rows[0].cells[idx].text = c
    for row in results[cols].itertuples(index=False):
        cells = table.add_row().cells
        for idx, val in enumerate(row):
            cells[idx].text = f"{val:.4f}" if isinstance(val, float) else str(val)

    doc.add_heading("2. Biểu đồ trực quan thực nghiệm", level=1)
    best_model = str(results.iloc[0]["model"])
    for img_path in [
        outputs_dir / "comparison_accuracy_f1.png",
        outputs_dir / "mobilenetv2_curves.png",
        outputs_dir / "confusion_matrices" / f"{model_slug(best_model)}.png",
    ]:
        if img_path.is_file():
            doc.add_picture(str(img_path), width=Inches(6.0))

    out_path = root / "Bao_cao_Chuong_3_4_Binh_An.docx"
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    make_report(parser.parse_args().project_dir)