from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.shared import Inches
import pandas as pd

from src.experiment_data import read_experiment


def generate(project_dir: str | Path = ".") -> Path:
    root = Path(project_dir).resolve()
    outputs_dir = root / "outputs"
    _, info = read_experiment(root)
    results = pd.read_csv(outputs_dir / "results_all.csv")

    doc = Document()
    doc.add_heading("BÁO CÁO TỔNG HỢP ĐỒ ÁN HỌC MÁY (CHƯƠNG 1 ĐẾN CHƯƠNG 6) — NHÓM 3", level=0)
    doc.add_heading("Chương 1 & 2: Tổng quan bài toán và Khám phá dữ liệu", level=1)
    doc.add_paragraph(
        f"Bộ dữ liệu Kaggle Fruit and Vegetable Image Recognition sau khi lọc {info['exact_duplicate_removed']} "
        f"ảnh trùng SHA-256 còn {info['n_images']} ảnh hợp lệ trên {info['n_classes']} lớp."
    )
    for eda_img in ["class_counts.png", "image_sizes.png", "rgb_hsv_histograms.png"]:
        p = outputs_dir / "eda" / eda_img
        if p.is_file():
            doc.add_picture(str(p), width=Inches(5.8))

    doc.add_heading("Chương 3, 4, 5 & 6: Huấn luyện, Đánh giá 13 mô hình và Kết luận", level=1)
    best = results.iloc[0]
    doc.add_paragraph(
        f"Mô hình đạt Validation Macro F1 cao nhất là {best['model']} "
        f"(Val F1 = {best['val_f1_macro']*100:.2f}%, Test Macro F1 = {best['f1_macro']*100:.2f}%, "
        f"Test Accuracy = {best['accuracy']*100:.2f}%)."
    )

    cols = ["model", "family", "accuracy", "f1_macro", "f1_weighted", "val_f1_macro", "train_seconds"]
    table = doc.add_table(rows=1, cols=len(cols))
    table.style = "Table Grid"
    for idx, c in enumerate(cols):
        table.rows[0].cells[idx].text = c
    for row in results[cols].itertuples(index=False):
        cells = table.add_row().cells
        for idx, val in enumerate(row):
            cells[idx].text = f"{val:.4f}" if isinstance(val, float) else str(val)

    for chart_name in ["comparison_accuracy_f1.png", "comparison_training_time.png"]:
        p = outputs_dir / chart_name
        if p.is_file():
            doc.add_picture(str(p), width=Inches(6.0))

    out_path = root / "Bao_cao_Tong_hop_Chuong_1_den_6.docx"
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    generate(parser.parse_args().project_dir)