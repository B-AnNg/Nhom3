"""Ứng dụng demo và phân tích thực nghiệm đồ án Học máy — Nhóm 3.

Sử dụng dữ liệu và checkpoint đã huấn luyện trên bộ dữ liệu Kaggle
Fruit and Vegetable Image Recognition.
"""
from __future__ import annotations

import io
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.predict import Predictor

ROOT = Path(os.environ.get("FRUIT_PROJECT_DIR", Path(__file__).resolve().parent)).resolve()
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
DATA = ROOT / "data"

KAGGLE_URL = "https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition"
MAX_IMAGE_BYTES = 15 * 1024 * 1024

TRANSLATIONS: dict[str, str] = {
    "apple": "Táo",
    "banana": "Chuối",
    "beetroot": "Củ dền",
    "bell pepper": "Ớt chuông",
    "cabbage": "Bắp cải",
    "capsicum": "Ớt ngọt",
    "carrot": "Cà rốt",
    "cauliflower": "Súp lơ",
    "chilli pepper": "Ớt cay",
    "corn": "Bắp",
    "cucumber": "Dưa chuột",
    "eggplant": "Cà tím",
    "garlic": "Tỏi",
    "ginger": "Gừng",
    "grapes": "Nho",
    "jalepeno": "Ớt jalapeño",
    "kiwi": "Kiwi",
    "lemon": "Chanh vàng",
    "lettuce": "Xà lách",
    "mango": "Xoài",
    "onion": "Hành tây",
    "orange": "Cam",
    "paprika": "Ớt paprika",
    "pear": "Lê",
    "peas": "Đậu Hà Lan",
    "pineapple": "Dứa",
    "pomegranate": "Lựu",
    "potato": "Khoai tây",
    "raddish": "Củ cải",
    "soy beans": "Đậu nành",
    "spinach": "Rau bina",
    "sweetcorn": "Ngô ngọt",
    "sweetpotato": "Khoai lang",
    "tomato": "Cà chua",
    "turnip": "Củ cải turnip",
    "watermelon": "Dưa hấu",
}

CLASSICAL_SLUGS: dict[str, str] = {
    "dummy_classifier": "Dummy Classifier",
    "logistic_regression": "Logistic Regression",
    "gaussian_naive_bayes": "Gaussian Naive Bayes",
    "k_nearest_neighbors": "k-Nearest Neighbors",
    "linear_svm": "Linear SVM",
    "rbf_svm": "RBF SVM",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "mlp_classifier": "MLP Classifier",
}

FAMILY_LABELS: dict[str, str] = {
    "deep_learning": "Học sâu",
    "classical": "ML cổ điển",
}

CHECK_LABELS: dict[str, str] = {
    "dataset_manifest": "Tệp chỉ mục dữ liệu (data_info & splits)",
    "stratified_splits": "Phân chia stratified 70 / 15 / 15",
    "eda": "Bộ biểu đồ khám phá dữ liệu (EDA)",
    "results_13_models": "Bảng kết quả 13 mô hình khớp chữ ký",
    "classical_checkpoints": "12 tệp mô hình ML cổ điển (.joblib)",
    "mobilenet_checkpoint": "Tệp trọng số MobileNetV2 (.pt)",
    "best_model": "Metadata mô hình tốt nhất (best_model.json)",
    "confusion_matrices": "13 ma trận nhầm lẫn trên tập Test",
    "error_analysis": "13 bảng phân tích lỗi dự đoán",
    "comparison_charts": "Biểu đồ so sánh & đường cong huấn luyện",
    "report_chapter_3_4": "Báo cáo Chương 3–4",
    "report_chapter_1_6": "Báo cáo tổng hợp Chương 1–6",
    "demo_source": "Mã nguồn giao diện demo (app.py)",
}


def translated(label: str) -> str:
    text = str(label).strip()
    return TRANSLATIONS.get(text, text.replace("_", " ").title())


def bilingual_label(label: str) -> str:
    vi = translated(label)
    raw = str(label).strip()
    return vi if vi.lower() == raw.lower() else f"{vi} ({raw})"


def model_slug(name: str) -> str:
    if name == "MobileNet tinh chỉnh":
        return "mobilenet_refined"
    return name.lower().replace("-", "_").replace(" ", "_")


def file_mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


@st.cache_data(max_entries=32)
def load_json(path_str: str, mtime: int) -> dict[str, Any] | None:
    del mtime
    try:
        return json.loads(Path(path_str).read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        return None


@st.cache_data(max_entries=64)
def load_csv(path_str: str, mtime: int, index_col: int | None = None) -> pd.DataFrame:
    del mtime
    try:
        return pd.read_csv(path_str, index_col=index_col)
    except (FileNotFoundError, OSError, ValueError, pd.errors.EmptyDataError):
        return pd.DataFrame()


@st.cache_resource(max_entries=4, show_spinner="Đang nạp mô hình...")
def load_predictor(path_str: str, last_modified: int, dataset_mtime: int) -> Predictor:
    del last_modified
    info = load_json(str(DATA / "data_info.json"), dataset_mtime)
    if not info:
        raise ValueError("Chưa có dữ liệu huấn luyện thật (data/data_info.json).")
    return Predictor(path_str, info["data_signature_sha256"], info["class_names"])


def format_seconds(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    sec = float(value)
    if sec >= 60:
        minutes, rem = divmod(sec, 60)
        return f"{int(minutes)} phút {rem:04.1f} giây"
    if sec >= 1:
        return f"{sec:.2f} giây"
    return f"{sec * 1000:.0f} ms"


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    return f"{num_bytes / 1024:.1f} KB"


def parse_params(raw: Any) -> dict[str, str]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return {}
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        return {}
    cleaned: dict[str, str] = {}
    for k, v in parsed.items():
        short_key = str(k).replace("model__estimator__", "").replace("model__", "")
        cleaned[short_key] = str(v)
    return cleaned


def available_models(
    info: dict[str, Any] | None,
    results: pd.DataFrame,
    best_info: dict[str, Any] | None,
) -> dict[str, Path]:
    if not info:
        return {}
    found: dict[str, Path] = {}
    for path in sorted(MODELS.glob("*.joblib")):
        if path.name == "model.joblib":
            continue
        if path.stem in CLASSICAL_SLUGS:
            found[CLASSICAL_SLUGS[path.stem]] = path
    mobile = MODELS / "mobilenetv2_best.pt"
    if mobile.is_file():
        found["MobileNetV2"] = mobile
    refined = MODELS / "mobilenet_refined.pt"
    if refined.is_file() and not results.empty and results["model"].eq("MobileNet tinh chỉnh").any():
        found["MobileNet tinh chỉnh"] = refined
    if not results.empty:
        found = {name: path for name, path in found.items() if name in set(results["model"])}

    best_name = best_info.get("model") if best_info else None
    val_scores: dict[str, float] = {}
    if not results.empty and {"model", "val_f1_macro"}.issubset(results.columns):
        val_scores = dict(zip(results["model"].astype(str), results["val_f1_macro"].astype(float)))

    def sort_key(name: str) -> tuple[int, float, str]:
        is_best = 0 if name == best_name else 1
        score = val_scores.get(name, -1.0)
        return (is_best, -score, name)

    ordered_names = sorted(found.keys(), key=sort_key)
    return {name: found[name] for name in ordered_names}


def build_prediction_chart(prob_df: pd.DataFrame) -> alt.Chart:
    chart_df = prob_df.copy()
    chart_df["Nhóm"] = np.where(chart_df["Hạng"] == 1, "Dự đoán hàng đầu", "Ứng viên khác")
    chart_df["Nhãn điểm"] = chart_df["Xác suất (%)"].map(lambda v: f"{v:.1f}%")
    max_val = max(float(chart_df["Xác suất (%)"].max()), 10.0)
    x_upper = min(100.0, max(max_val * 1.18, max_val + 8.0))

    bars = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=4, height=22)
        .encode(
            x=alt.X(
                "Xác suất (%):Q",
                title="Xác suất ước lượng (%)",
                scale=alt.Scale(domain=[0, x_upper]),
            ),
            y=alt.Y("Loại:N", sort="-x", title=None),
            color=alt.Color("Nhóm:N", legend=None),
            tooltip=[
                alt.Tooltip("Loại:N", title="Loại"),
                alt.Tooltip("Nhãn gốc:N", title="Nhãn Kaggle"),
                alt.Tooltip("Xác suất (%):Q", title="Xác suất (%)", format=".2f"),
            ],
        )
    )
    labels = (
        alt.Chart(chart_df)
        .mark_text(align="left", baseline="middle", dx=6, fontSize=12)
        .encode(
            x=alt.X("Xác suất (%):Q"),
            y=alt.Y("Loại:N", sort="-x"),
            text="Nhãn điểm:N",
        )
    )
    row_height = max(130, len(chart_df) * 34 + 28)
    return (bars + labels).properties(height=row_height).configure_view(strokeWidth=0)


def build_model_comparison_chart(df: pd.DataFrame, mode: str) -> alt.Chart:
    ordered_models = df["model"].tolist()
    if mode == "Accuracy & Macro F1":
        melted = df.melt(
            id_vars=["model", "family_vi"],
            value_vars=["accuracy_pct", "f1_macro_pct"],
            var_name="metric_key",
            value_name="score",
        )
        melted["Chỉ số"] = melted["metric_key"].map(
            {"accuracy_pct": "Accuracy (Test)", "f1_macro_pct": "Macro F1 (Test)"}
        )
        chart = (
            alt.Chart(melted)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("score:Q", title="Điểm số (%)", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("model:N", sort=ordered_models, title=None),
                yOffset=alt.YOffset("Chỉ số:N"),
                color=alt.Color("Chỉ số:N", legend=alt.Legend(orient="top", title=None)),
                tooltip=[
                    alt.Tooltip("model:N", title="Mô hình"),
                    alt.Tooltip("family_vi:N", title="Nhóm"),
                    alt.Tooltip("Chỉ số:N", title="Chỉ số"),
                    alt.Tooltip("score:Q", title="Giá trị (%)", format=".2f"),
                ],
            )
            .properties(height=max(320, len(ordered_models) * 34 + 40))
            .configure_view(strokeWidth=0)
        )
        return chart

    plot_df = df.copy()
    plot_df["Nhãn"] = plot_df["f1_macro_pct"].map(lambda v: f"{v:.1f}%")
    bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusEnd=4, height=20)
        .encode(
            x=alt.X("f1_macro_pct:Q", title="Test Macro F1 (%)", scale=alt.Scale(domain=[0, 104])),
            y=alt.Y("model:N", sort=ordered_models, title=None),
            color=alt.Color("family_vi:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=[
                alt.Tooltip("model:N", title="Mô hình"),
                alt.Tooltip("family_vi:N", title="Nhóm"),
                alt.Tooltip("f1_macro_pct:Q", title="Macro F1 (%)", format=".2f"),
                alt.Tooltip("accuracy_pct:Q", title="Accuracy (%)", format=".2f"),
                alt.Tooltip("val_f1_pct:Q", title="Val Macro F1 (%)", format=".2f"),
            ],
        )
    )
    text = (
        alt.Chart(plot_df)
        .mark_text(align="left", baseline="middle", dx=6, fontSize=11)
        .encode(
            x=alt.X("f1_macro_pct:Q"),
            y=alt.Y("model:N", sort=ordered_models),
            text="Nhãn:N",
        )
    )
    return (bars + text).properties(height=max(320, len(ordered_models) * 30 + 36)).configure_view(strokeWidth=0)


def build_training_time_chart(df: pd.DataFrame) -> alt.Chart | None:
    time_df = df.dropna(subset=["train_seconds"]).sort_values("train_seconds", ascending=False).copy()
    if time_df.empty:
        return None
    time_df["Nhãn"] = time_df["train_seconds"].map(format_seconds)
    max_s = max(float(time_df["train_seconds"].max()), 1.0)
    bars = (
        alt.Chart(time_df)
        .mark_bar(cornerRadiusEnd=4, height=20)
        .encode(
            x=alt.X(
                "train_seconds:Q",
                title="Thời gian huấn luyện và tối ưu (giây)",
                scale=alt.Scale(domain=[0, max_s * 1.18]),
            ),
            y=alt.Y("model:N", sort="-x", title=None),
            color=alt.Color("family_vi:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=[
                alt.Tooltip("model:N", title="Mô hình"),
                alt.Tooltip("family_vi:N", title="Nhóm"),
                alt.Tooltip("train_seconds:Q", title="Giây", format=".2f"),
            ],
        )
    )
    text = (
        alt.Chart(time_df)
        .mark_text(align="left", baseline="middle", dx=6, fontSize=11)
        .encode(
            x=alt.X("train_seconds:Q"),
            y=alt.Y("model:N", sort="-x"),
            text="Nhãn:N",
        )
    )
    return (bars + text).properties(height=max(320, len(time_df) * 28 + 36)).configure_view(strokeWidth=0)


def build_mobilenet_history_charts(hist_df: pd.DataFrame) -> tuple[alt.Chart, alt.Chart]:
    df = hist_df.copy().reset_index(drop=True)
    df["step"] = np.arange(1, len(df) + 1)
    df["stage_vi"] = df["stage"].map(
        {"frozen_head": "Đóng băng backbone", "fine_tune": "Tinh chỉnh 3 block cuối"}
    ).fillna(df["stage"])

    ft_rows = df[df["stage"] == "fine_tune"]
    boundary_step = float(ft_rows["step"].iloc[0]) - 0.5 if not ft_rows.empty else None

    def make_panel(train_col: str, val_col: str, y_title: str, is_pct: bool) -> alt.Chart:
        long_df = df.melt(
            id_vars=["step", "stage_vi", "epoch"],
            value_vars=[train_col, val_col],
            var_name="series_key",
            value_name="val",
        ).dropna(subset=["val"])
        if is_pct:
            long_df["val"] = long_df["val"] * 100.0
        long_df["Đường"] = long_df["series_key"].map({train_col: "Train", val_col: "Validation"})

        y_scale = alt.Scale(domain=[0, 100]) if is_pct else alt.Scale(zero=True)
        line = (
            alt.Chart(long_df)
            .mark_line(point=True, strokeWidth=2.2)
            .encode(
                x=alt.X("step:Q", title="Epoch tổng hợp", axis=alt.Axis(tickMinStep=1, format="d")),
                y=alt.Y("val:Q", title=y_title, scale=y_scale),
                color=alt.Color("Đường:N", legend=alt.Legend(orient="top", title=None)),
                tooltip=[
                    alt.Tooltip("step:Q", title="Epoch tổng"),
                    alt.Tooltip("stage_vi:N", title="Giai đoạn"),
                    alt.Tooltip("Đường:N", title="Tập"),
                    alt.Tooltip("val:Q", title=y_title, format=".2f" if is_pct else ".4f"),
                ],
            )
        )
        layers: list[alt.Chart] = [line]
        if boundary_step is not None:
            rule_df = pd.DataFrame({"x": [boundary_step], "note": ["Bắt đầu fine-tune"]})
            layers.append(
                alt.Chart(rule_df)
                .mark_rule(strokeDash=[4, 4], opacity=0.55)
                .encode(x="x:Q", tooltip=[alt.Tooltip("note:N", title="Mốc")])
            )
        return alt.layer(*layers).properties(height=270).configure_view(strokeWidth=0)

    loss_chart = make_panel("train_loss", "val_loss", "Cross-Entropy Loss", is_pct=False)
    f1_chart = make_panel("train_f1_macro", "val_f1_macro", "Macro F1 (%)", is_pct=True)
    return loss_chart, f1_chart


def build_per_class_f1_chart(class_df: pd.DataFrame) -> alt.Chart:
    plot_df = class_df.sort_values("F1 (%)", ascending=False).copy()
    plot_df["Nhãn"] = plot_df["F1 (%)"].map(lambda v: f"{v:.1f}%")
    bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusEnd=4, height=20)
        .encode(
            x=alt.X("F1 (%):Q", title="F1-score theo lớp (%)", scale=alt.Scale(domain=[0, 108])),
            y=alt.Y("Loại:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("Loại:N", title="Loại"),
                alt.Tooltip("Nhãn gốc:N", title="Nhãn Kaggle"),
                alt.Tooltip("Precision (%):Q", title="Precision (%)", format=".2f"),
                alt.Tooltip("Recall (%):Q", title="Recall (%)", format=".2f"),
                alt.Tooltip("F1 (%):Q", title="F1 (%)", format=".2f"),
                alt.Tooltip("Mẫu Test:Q", title="Số mẫu Test"),
            ],
        )
    )
    labels = (
        alt.Chart(plot_df)
        .mark_text(align="left", baseline="middle", dx=6, fontSize=11)
        .encode(x="F1 (%):Q", y=alt.Y("Loại:N", sort="-x"), text="Nhãn:N")
    )
    return (bars + labels).properties(height=max(260, len(plot_df) * 30 + 30)).configure_view(strokeWidth=0)


def build_eda_split_chart(counts_df: pd.DataFrame) -> alt.Chart:
    melted = counts_df.melt(
        id_vars=["Loại", "Nhãn gốc", "Tổng"],
        value_vars=["Train", "Validation", "Test"],
        var_name="Tập",
        value_name="Số ảnh",
    )
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("Loại:N", sort=counts_df["Loại"].tolist(), title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("Số ảnh:Q", title="Số lượng ảnh"),
            color=alt.Color(
                "Tập:N",
                sort=["Train", "Validation", "Test"],
                legend=alt.Legend(orient="top", title=None),
            ),
            order=alt.Order("Tập:N", sort="ascending"),
            tooltip=[
                alt.Tooltip("Loại:N", title="Loại"),
                alt.Tooltip("Nhãn gốc:N", title="Nhãn Kaggle"),
                alt.Tooltip("Tập:N", title="Tập dữ liệu"),
                alt.Tooltip("Số ảnh:Q", title="Số ảnh"),
                alt.Tooltip("Tổng:Q", title="Tổng cộng"),
            ],
        )
        .properties(height=340)
        .configure_view(strokeWidth=0)
    )


def top_confusion_pairs(cm_df: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    pairs: list[dict[str, Any]] = []
    for true_lbl in cm_df.index:
        for pred_lbl in cm_df.columns:
            if str(true_lbl) == str(pred_lbl):
                continue
            count = int(cm_df.loc[true_lbl, pred_lbl])
            if count > 0:
                pairs.append(
                    {
                        "Nhãn thực tế": bilingual_label(str(true_lbl)),
                        "Nhầm thành": bilingual_label(str(pred_lbl)),
                        "Số ảnh": count,
                    }
                )
    if not pairs:
        return pd.DataFrame()
    return (
        pd.DataFrame(pairs)
        .sort_values(["Số ảnh", "Nhãn thực tế"], ascending=[False, True])
        .head(limit)
        .reset_index(drop=True)
    )


def format_top3_cell(raw_top3: Any) -> str:
    if raw_top3 is None or (isinstance(raw_top3, float) and np.isnan(raw_top3)):
        return "—"
    try:
        items = json.loads(str(raw_top3))
        return " · ".join(f"{translated(item['label'])} {float(item['score']) * 100:.1f}%" for item in items[:3])
    except (TypeError, ValueError, KeyError):
        return "—"


def clear_history() -> None:
    st.session_state.predict_history = []
    st.session_state.last_prediction = None


# ---------------------------------------------------------------------------
# Page setup & state initialization
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Phân loại rau củ quả — Nhóm 3",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "predict_history" not in st.session_state:
    st.session_state.predict_history = []
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

dataset_mtime = file_mtime(DATA / "data_info.json")
info = load_json(str(DATA / "data_info.json"), dataset_mtime)
best_info = load_json(str(MODELS / "best_model.json"), file_mtime(MODELS / "best_model.json"))
if info and best_info and best_info.get("data_signature_sha256", info["data_signature_sha256"]) != info["data_signature_sha256"]:
    best_info = None
results_path = OUTPUTS / "results_all.csv"
results = load_csv(str(results_path), file_mtime(results_path)) if results_path.is_file() else pd.DataFrame()

signature_mismatch = False
if info is not None and not results.empty:
    if (
        "data_signature_sha256" not in results.columns
        or not results["data_signature_sha256"].eq(info["data_signature_sha256"]).all()
    ):
        signature_mismatch = True
        results = pd.DataFrame()

model_choices = available_models(info, results, best_info)
best_model_name = str(best_info["model"]) if best_info and best_info.get("model") else None

val_score_map: dict[str, float] = {}
family_map: dict[str, str] = {}
if not results.empty and "model" in results.columns:
    if "val_f1_macro" in results.columns:
        val_score_map = dict(zip(results["model"].astype(str), results["val_f1_macro"].astype(float)))
    if "family" in results.columns:
        family_map = dict(zip(results["model"].astype(str), results["family"].astype(str)))


def format_model_option(name: str) -> str:
    fam = FAMILY_LABELS.get(family_map.get(name, "deep_learning" if name == "MobileNetV2" else "classical"), "")
    val = val_score_map.get(name)
    if name == best_model_name and val is not None:
        return f"{name} — Mặc định (Val F1: {val * 100:.1f}%)"
    if name == best_model_name:
        return f"{name} — Mặc định"
    if val is not None:
        return f"{name} ({fam} · Val F1: {val * 100:.1f}%)"
    return f"{name} ({fam})" if fam else name


# ---------------------------------------------------------------------------
# Sidebar — concise experiment context
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Đồ án Học máy")
    st.caption("Nhóm 3 · Phân loại ảnh rau củ quả")

    if info:
        split_counts = info.get("split_counts", {})
        summary_rows: dict[str, str] = {
            "Số lớp nhãn": str(info.get("n_classes", "—")),
            "Ảnh hợp lệ": f"{int(info.get('n_images', 0)):,}",
            "Chia tập": f"{split_counts.get('train', 0)} / {split_counts.get('validation', 0)} / {split_counts.get('test', 0)}",
            "Mô hình đánh giá": str(len(results)) if not results.empty else str(len(model_choices)),
        }
        if best_info and best_info.get("model"):
            best_val = best_info.get("val_f1_macro")
            best_text = (
                f"{best_info['model']} ({float(best_val) * 100:.1f}%)"
                if best_val is not None
                else str(best_info["model"])
            )
            summary_rows["Tốt nhất (Val F1)"] = best_text
        st.table(summary_rows, border="horizontal", alt="Tóm tắt thông số thực nghiệm")
    else:
        st.info("Chưa có dữ liệu chuẩn bị. Chạy `src.prepare` và huấn luyện trước khi dự đoán.")

    st.link_button("Mở nguồn dữ liệu Kaggle", KAGGLE_URL, width="stretch")

    if info and info.get("class_names"):
        with st.expander(f"Danh sách {len(info['class_names'])} lớp huấn luyện"):
            class_lines = [f"- {bilingual_label(c)}" for c in info["class_names"]]
            st.markdown("\n".join(class_lines))

    if info:
        sig_short = str(info.get("data_signature_sha256", ""))[:10]
        st.caption(f"Tỷ lệ 70 / 15 / 15 · Seed {info.get('seed', 42)} · Hash `{sig_short}`")


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.title("Hệ thống phân loại rau củ quả")
st.caption(
    "So sánh 12 thuật toán học máy cổ điển (RGB/HSV, HOG, GLCM) và học sâu MobileNetV2 "
    "trên bộ dữ liệu Kaggle Fruit and Vegetable Image Recognition."
)

if signature_mismatch:
    st.warning(
        "Tệp `outputs/results_all.csv` không trùng chữ ký SHA-256 với `data/data_info.json` hiện tại. "
        "Hãy chạy lại quy trình đánh giá để đồng bộ số liệu.",
        title="Bảng kết quả chưa đồng bộ với bộ dữ liệu",
    )


# ---------------------------------------------------------------------------
# Primary Navigation Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_models, tab_eda, tab_guide = st.tabs(
    [
        "Nhận diện ảnh",
        "So sánh mô hình",
        "Khám phá dữ liệu",
        "Quy trình & hướng dẫn",
    ],
    on_change="rerun",
)


# ===========================================================================
# TAB 1: IMAGE PREDICTION
# ===========================================================================
with tab_predict:
    if not model_choices:
        st.warning(
            "Chưa tìm thấy checkpoint mô hình phù hợp với bộ dữ liệu hiện tại trong thư mục `models/`.",
            title="Chưa có mô hình sẵn sàng",
        )
        st.code('python run_all.py --data-dir "DUONG_DAN_DATASET"', language="bash")
    else:
        with st.container(border=True):
            ctrl_model, ctrl_source, ctrl_thresh = st.columns([2.2, 1.3, 1.5], vertical_alignment="bottom")
            with ctrl_model:
                selected_model = st.selectbox(
                    "Mô hình sử dụng",
                    options=list(model_choices.keys()),
                    format_func=format_model_option,
                    key="predict_model_select",
                )
            with ctrl_source:
                input_source = (
                    st.segmented_control(
                        "Nguồn ảnh",
                        options=["Tải ảnh lên", "Chụp webcam"],
                        default="Tải ảnh lên",
                        key="predict_input_source",
                        width="stretch",
                    )
                    or "Tải ảnh lên"
                )
            with ctrl_thresh:
                threshold = st.slider(
                    "Ngưỡng cảnh báo tin cậy (%)",
                    min_value=10,
                    max_value=90,
                    value=40,
                    step=5,
                    key="predict_threshold",
                )

            if input_source == "Tải ảnh lên":
                selected_input = st.file_uploader(
                    "Chọn ảnh rau củ quả (JPG, PNG, WEBP — tối đa 15 MB)",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="predict_file_uploader",
                )
            else:
                selected_input = st.camera_input(
                    "Chụp trực tiếp từ webcam",
                    key="predict_camera_input",
                )

        if tab_predict.open:
            if selected_input is None:
                with st.container(border=True):
                    st.markdown("**Hướng dẫn thử nghiệm nhanh**")
                    st.write(
                        "Tải một ảnh chụp rõ đối tượng rau củ quả hoặc chuyển sang chế độ webcam ở khung phía trên. "
                        "Mặc định hệ thống chọn mô hình có Validation Macro-F1 cao nhất."
                    )
                    if info and info.get("class_names"):
                        supported = ", ".join(translated(c) for c in info["class_names"])
                        st.caption(f"Phạm vi {len(info['class_names'])} lớp đã huấn luyện: {supported}.")
            else:
                raw = selected_input.getvalue()
                if len(raw) > MAX_IMAGE_BYTES:
                    st.error(
                        f"Tệp ảnh có dung lượng {format_bytes(len(raw))}, vượt mức tối đa 15 MB. "
                        "Vui lòng chọn ảnh nhẹ hơn.",
                        title="Dung lượng ảnh quá lớn",
                    )
                else:
                    path = model_choices[selected_model]
                    try:
                        with Image.open(io.BytesIO(raw)) as opened:
                            img_format = opened.format or "RGB"
                            picture = Predictor.normalize_image(opened)
                            picture.load()
                        img_w, img_h = picture.size

                        weights_mtime = file_mtime(path)
                        classifier = load_predictor(str(path), weights_mtime, dataset_mtime)
                        fingerprint = (hashlib.sha256(raw).hexdigest(), path.name, weights_mtime, dataset_mtime)
                        cached = st.session_state.get("prediction_cache")
                        if cached and cached[0] == fingerprint:
                            _, probs, latency_ms = cached
                        else:
                            t0 = time.perf_counter()
                            probs = classifier.probabilities(picture)
                            latency_ms = (time.perf_counter() - t0) * 1000.0
                            st.session_state.prediction_cache = (fingerprint, probs, latency_ms)

                        order = np.argsort(-probs, kind="stable")
                        all_rows = [
                            {
                                "Hạng": rank,
                                "Loại": translated(str(classifier.classes[idx])),
                                "Nhãn gốc": str(classifier.classes[idx]),
                                "Xác suất (%)": round(float(probs[idx] * 100.0), 2),
                            }
                            for rank, idx in enumerate(order, start=1)
                        ]
                        prob_df = pd.DataFrame(all_rows)
                        top = all_rows[0]
                        score = float(top["Xác suất (%)"])
                        second_score = float(all_rows[1]["Xác suất (%)"]) if len(all_rows) > 1 else 0.0
                        margin = score - second_score
                        review_required = classifier.threshold is not None and probs[order[0]] < classifier.threshold

                        left_col, right_col = st.columns([1.0, 1.25], gap="large")
                        with left_col:
                            with st.container(border=True):
                                st.caption("Ảnh đầu vào")
                                st.image(
                                    picture,
                                    width="stretch",
                                    alt=f"Ảnh đầu vào {selected_input.name}",
                                )
                                st.caption(
                                    f"Tệp: {selected_input.name} · {img_w} × {img_h} px · "
                                    f"{img_format} · {format_bytes(len(raw))}"
                                )

                        with right_col:
                            with st.container(border=True):
                                head_left, head_right = st.columns([3, 1.4], vertical_alignment="center")
                                with head_left:
                                    st.caption("Kết quả phân loại")
                                    st.markdown("### Cần kiểm tra" if review_required else f"### {top['Loại']}")
                                with head_right:
                                    with st.container(horizontal_alignment="right"):
                                        if review_required:
                                            st.badge("Cần đối chiếu", color="orange")
                                        elif score >= max(threshold, 70):
                                            st.badge("Độ tin cậy cao", color="green")
                                        elif score >= threshold:
                                            st.badge("Mức tin cậy vừa", color="blue")
                                        else:
                                            st.badge("Độ tin cậy thấp", color="orange")

                                st.caption(
                                    f"Nhãn gốc: `{top['Nhãn gốc']}` · Mô hình: {selected_model} · "
                                    f"Thời gian suy luận: {latency_ms:.0f} ms"
                                )

                                m1, m2 = st.columns(2)
                                m1.metric(
                                    "Độ tin cậy ước lượng",
                                    f"{score:.2f}%",
                                    border=True,
                                    height="stretch",
                                )
                                m2.metric(
                                    "Cách biệt so với hạng 2",
                                    f"+{margin:.2f} điểm %" if len(all_rows) > 1 else "—",
                                    border=True,
                                    height="stretch",
                                )

                                if review_required:
                                    st.warning(
                                        f"Gợi ý đứng đầu là {top['Loại']}. Điểm thấp hơn ngưỡng "
                                        f"{classifier.threshold:.0%} đã chọn trên tập validation."
                                    )
                                elif score < threshold:
                                    st.warning(
                                        f"Mức tin cậy {score:.2f}% thấp hơn ngưỡng {threshold}%. "
                                        "Nên đối chiếu top-3 bên dưới hoặc thử ảnh có ánh sáng và nền rõ hơn.",
                                        title="Cần kiểm tra lại kết quả",
                                    )

                                show_all_classes = st.toggle(
                                    f"Hiển thị phân bố cả {len(all_rows)} lớp",
                                    value=False,
                                    key="predict_show_all_classes",
                                )
                                display_df = prob_df if show_all_classes else prob_df.head(3)

                                st.altair_chart(
                                    build_prediction_chart(display_df),
                                    alt="Biểu đồ xác suất dự đoán cho các nhãn rau củ quả",
                                )
                                st.dataframe(
                                    display_df[["Loại", "Nhãn gốc", "Xác suất (%)"]],
                                    hide_index=True,
                                    column_config={
                                        "Loại": st.column_config.TextColumn("Loại"),
                                        "Nhãn gốc": st.column_config.TextColumn("Nhãn gốc"),
                                        "Xác suất (%)": st.column_config.ProgressColumn(
                                            "Xác suất",
                                            min_value=0.0,
                                            max_value=100.0,
                                            format="%.2f%%",
                                        ),
                                    },
                                    alt="Bảng xác suất các nhãn dự đoán",
                                )
                                st.caption(
                                    "Điểm xác suất từ softmax / predict_proba chỉ phản ánh mức phù hợp tương đối "
                                    "trong tập nhãn đã huấn luyện."
                                )

                        # Save session history (deduplicated per image + model)
                        if st.session_state.get("last_prediction") != fingerprint:
                            st.session_state.predict_history.insert(
                                0,
                                {
                                    "Thời điểm": datetime.now().strftime("%H:%M:%S"),
                                    "Ảnh": selected_input.name,
                                    "Mô hình": selected_model,
                                    "Kết quả": f"Cần kiểm tra ({top['Loại']})" if review_required else top["Loại"],
                                    "Nhãn gốc": top["Nhãn gốc"],
                                    "Độ tin cậy (%)": score,
                                    "Suy luận (ms)": round(latency_ms, 1),
                                },
                            )
                            st.session_state.last_prediction = fingerprint
                            del st.session_state.predict_history[100:]

                        # Optional side-by-side comparison across models on the same image
                        other_models = [m for m in model_choices if m != selected_model]
                        if other_models:
                            cmp_exp = st.expander(
                                "Đối chiếu nhanh cùng ảnh này trên các mô hình khác",
                                on_change="rerun",
                            )
                            if cmp_exp.open:
                                with cmp_exp:
                                    default_peers = [
                                        m
                                        for m in ("MobileNetV2", "Random Forest", "LightGBM")
                                        if m in other_models
                                    ][:2]
                                    peers = st.multiselect(
                                        "Chọn tối đa 4 mô hình để đối chiếu",
                                        options=other_models,
                                        default=default_peers,
                                        max_selections=4,
                                        key="predict_peer_models",
                                    )
                                    if peers:
                                        cmp_rows = [
                                            {
                                                "Mô hình": selected_model,
                                                "Nhóm": FAMILY_LABELS.get(
                                                    family_map.get(
                                                        selected_model,
                                                        "deep_learning"
                                                        if selected_model == "MobileNetV2"
                                                        else "classical",
                                                    ),
                                                    "—",
                                                ),
                                                "Dự đoán": top["Loại"],
                                                "Nhãn gốc": top["Nhãn gốc"],
                                                "Độ tin cậy (%)": score,
                                                "Suy luận (ms)": round(latency_ms, 1),
                                            }
                                        ]
                                        for peer_name in peers:
                                            peer_path = model_choices[peer_name]
                                            peer_clf = load_predictor(str(peer_path), file_mtime(peer_path), dataset_mtime)
                                            pt0 = time.perf_counter()
                                            peer_top = peer_clf.topk(picture, k=1)[0]
                                            peer_ms = (time.perf_counter() - pt0) * 1000.0
                                            cmp_rows.append(
                                                {
                                                    "Mô hình": peer_name,
                                                    "Nhóm": FAMILY_LABELS.get(
                                                        family_map.get(
                                                            peer_name,
                                                            "deep_learning"
                                                            if peer_name == "MobileNetV2"
                                                            else "classical",
                                                        ),
                                                        "—",
                                                    ),
                                                    "Dự đoán": translated(peer_top["label"]),
                                                    "Nhãn gốc": peer_top["label"],
                                                    "Độ tin cậy (%)": float(peer_top["percentage"]),
                                                    "Suy luận (ms)": round(peer_ms, 1),
                                                }
                                            )
                                        st.dataframe(
                                            pd.DataFrame(cmp_rows),
                                            hide_index=True,
                                            column_config={
                                                "Độ tin cậy (%)": st.column_config.ProgressColumn(
                                                    "Độ tin cậy",
                                                    min_value=0.0,
                                                    max_value=100.0,
                                                    format="%.2f%%",
                                                ),
                                                "Suy luận (ms)": st.column_config.NumberColumn(
                                                    "Suy luận", format="%.1f ms"
                                                ),
                                            },
                                            alt="Bảng đối chiếu dự đoán giữa nhiều mô hình trên cùng một ảnh",
                                        )
                    except (UnidentifiedImageError, OSError, ValueError, RuntimeError, KeyError) as exc:
                        st.error(f"Không thể xử lý ảnh hoặc mô hình: {exc}", title="Lỗi suy luận")
                    except Exception as exc:
                        st.error(
                            f"Kiểm tra tính tương thích thư viện hoặc tệp trọng số mô hình: {exc}",
                            title="Lỗi không xác định",
                        )

            if st.session_state.predict_history:
                hist_exp = st.expander(
                    f"Lịch sử dự đoán trong phiên ({len(st.session_state.predict_history)})"
                )
                with hist_exp:
                    hist_df = pd.DataFrame(st.session_state.predict_history)
                    st.dataframe(
                        hist_df,
                        hide_index=True,
                        column_config={
                            "Độ tin cậy (%)": st.column_config.ProgressColumn(
                                "Độ tin cậy",
                                min_value=0.0,
                                max_value=100.0,
                                format="%.2f%%",
                            ),
                            "Suy luận (ms)": st.column_config.NumberColumn("Suy luận", format="%.1f ms"),
                        },
                        alt="Lịch sử dự đoán trong phiên làm việc hiện tại",
                    )
                    with st.container(horizontal=True):
                        st.download_button(
                            "Tải lịch sử CSV",
                            hist_df.to_csv(index=False).encode("utf-8-sig"),
                            file_name="lich_su_du_doan.csv",
                            mime="text/csv",
                        )
                        st.button("Xóa lịch sử", on_click=clear_history)


# ===========================================================================
# TAB 2: MODEL COMPARISON & DIAGNOSTICS
# ===========================================================================
if tab_models.open:
    with tab_models:
        if results.empty:
            st.info(
                "Chưa có tệp `outputs/results_all.csv` hợp lệ từ dữ liệu thật. "
                "Chạy `run_all.py` để sinh bảng đối chiếu 13 mô hình."
            )
        else:
            df_res = results.copy()
            df_res["family_vi"] = df_res["family"].map(FAMILY_LABELS).fillna(df_res["family"])
            for col, pct_col in [
                ("accuracy", "accuracy_pct"),
                ("precision_macro", "precision_macro_pct"),
                ("recall_macro", "recall_macro_pct"),
                ("f1_macro", "f1_macro_pct"),
                ("f1_weighted", "f1_weighted_pct"),
                ("val_f1_macro", "val_f1_pct"),
                ("cv_f1_macro", "cv_f1_pct"),
            ]:
                if col in df_res.columns:
                    df_res[pct_col] = df_res[col] * 100.0

            best_row = df_res.sort_values(["val_f1_macro", "model"], ascending=[False, True]).iloc[0]
            classical_df = df_res[df_res["family"] == "classical"]
            best_classical = (
                classical_df.sort_values("f1_macro", ascending=False).iloc[0]
                if not classical_df.empty
                else None
            )

            # Top KPI Strip
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Mô hình tốt nhất (Val F1)",
                str(best_row["model"]),
                delta=f"Val Macro F1: {best_row['val_f1_macro'] * 100:.2f}%",
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )
            k2.metric(
                "Test Macro F1 cao nhất",
                f"{best_row['f1_macro'] * 100:.2f}%",
                delta=f"Test Accuracy: {best_row['accuracy'] * 100:.2f}%",
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )
            if best_classical is not None:
                k3.metric(
                    "ML cổ điển tốt nhất",
                    str(best_classical["model"]),
                    delta=f"Test Macro F1: {best_classical['f1_macro'] * 100:.2f}%",
                    delta_color="off",
                    delta_arrow="off",
                    border=True,
                    height="stretch",
                )
                gap_pts = (float(best_row["f1_macro"]) - float(best_classical["f1_macro"])) * 100.0
                k4.metric(
                    "Chênh lệch Học sâu – ML",
                    f"+{gap_pts:.2f} điểm %",
                    delta=f"Tổng cộng {len(df_res)} mô hình",
                    delta_color="off",
                    delta_arrow="off",
                    border=True,
                    height="stretch",
                )
            else:
                k3.metric("Tổng số mô hình", str(len(df_res)), border=True, height="stretch")
                k4.metric("Tập đánh giá", "Test (15%)", border=True, height="stretch")

            # Filter & sort bar
            f_col1, f_col2, f_col3 = st.columns([1.4, 1.5, 1.0], vertical_alignment="bottom")
            with f_col1:
                family_filter = (
                    st.segmented_control(
                        "Nhóm thuật toán",
                        options=["Tất cả", "Học sâu", "ML cổ điển"],
                        default="Tất cả",
                        key="models_family_filter",
                        width="stretch",
                    )
                    or "Tất cả"
                )
            with f_col2:
                sort_label = st.selectbox(
                    "Sắp xếp theo",
                    options=[
                        "Macro F1 (Test)",
                        "Accuracy (Test)",
                        "Validation Macro F1",
                        "Thời gian huấn luyện",
                    ],
                    key="models_sort_metric",
                )
            with f_col3:
                st.download_button(
                    "Tải bảng kết quả CSV",
                    results.to_csv(index=False).encode("utf-8-sig"),
                    file_name="ket_qua_mo_hinh.csv",
                    mime="text/csv",
                    width="stretch",
                )

            filtered = df_res.copy()
            if family_filter != "Tất cả":
                filtered = filtered[filtered["family_vi"] == family_filter]

            sort_map = {
                "Macro F1 (Test)": ("f1_macro", False),
                "Accuracy (Test)": ("accuracy", False),
                "Validation Macro F1": ("val_f1_macro", False),
                "Thời gian huấn luyện": ("train_seconds", True),
            }
            sort_col, sort_asc = sort_map[sort_label]
            filtered = filtered.sort_values(sort_col, ascending=sort_asc, na_position="last").reset_index(
                drop=True
            )

            # Charts row
            chart_left, chart_right = st.columns([1.15, 1.0], gap="medium")
            with chart_left:
                with st.container(border=True):
                    st.markdown("**Hiệu quả phân loại trên tập Test**")
                    metric_view = (
                        st.segmented_control(
                            "Chế độ biểu đồ",
                            options=["Macro F1 theo nhóm", "Accuracy & Macro F1"],
                            default="Macro F1 theo nhóm",
                            label_visibility="collapsed",
                            key="models_chart_mode",
                            width="content",
                        )
                        or "Macro F1 theo nhóm"
                    )
                    st.altair_chart(
                        build_model_comparison_chart(filtered, metric_view),
                        alt="Biểu đồ so sánh hiệu quả các mô hình trên tập Test",
                    )

            with chart_right:
                with st.container(border=True):
                    st.markdown("**Huấn luyện & hiệu năng**")
                    right_mode = (
                        st.segmented_control(
                            "Biểu đồ phụ",
                            options=["Đường cong MobileNetV2", "Thời gian huấn luyện"],
                            default="Đường cong MobileNetV2",
                            label_visibility="collapsed",
                            key="models_right_chart_mode",
                            width="content",
                        )
                        or "Đường cong MobileNetV2"
                    )

                    if right_mode == "Đường cong MobileNetV2":
                        hist_path = OUTPUTS / "mobilenetv2_training_history.csv"
                        hist_df = (
                            load_csv(str(hist_path), file_mtime(hist_path))
                            if hist_path.is_file()
                            else pd.DataFrame()
                        )
                        if not hist_df.empty:
                            loss_chart, f1_chart = build_mobilenet_history_charts(hist_df)
                            curve_tab1, curve_tab2 = st.tabs(["Macro F1 theo epoch", "Hàm mất mát (Loss)"])
                            with curve_tab1:
                                st.altair_chart(
                                    f1_chart,
                                    alt="Đường cong Macro F1 của MobileNetV2 trên tập Train và Validation",
                                )
                            with curve_tab2:
                                st.altair_chart(
                                    loss_chart,
                                    alt="Đường cong hàm mất mát của MobileNetV2 trên tập Train và Validation",
                                )
                            st.caption(
                                "Đường nét đứt đánh dấu mốc chuyển từ huấn luyện đầu phân loại (frozen head) "
                                "sang tinh chỉnh 3 block cuối (fine-tune)."
                            )
                        elif (OUTPUTS / "mobilenetv2_curves.png").is_file():
                            st.image(
                                str(OUTPUTS / "mobilenetv2_curves.png"),
                                width="stretch",
                                alt="Đường cong Loss và Accuracy của MobileNetV2",
                            )
                        else:
                            st.caption("Chưa có dữ liệu lịch sử huấn luyện MobileNetV2.")
                    else:
                        time_chart = build_training_time_chart(filtered)
                        if time_chart is not None:
                            st.altair_chart(
                                time_chart,
                                alt="Biểu đồ so sánh thời gian huấn luyện các mô hình",
                            )
                            st.caption("Thời gian bao gồm bước tìm kiếm siêu tham số CV (với nhóm ML cổ điển).")
                        else:
                            st.caption("Chưa có số liệu thời gian huấn luyện cho nhóm đã chọn.")

            # Full summary dataframe
            with st.container(border=True):
                st.markdown("**Bảng tổng hợp chỉ số đánh giá**")
                table_cols = [
                    c
                    for c in [
                        "model",
                        "family_vi",
                        "accuracy_pct",
                        "f1_macro_pct",
                        "precision_macro_pct",
                        "recall_macro_pct",
                        "f1_weighted_pct",
                        "val_f1_pct",
                        "cv_f1_pct",
                        "train_seconds",
                    ]
                    if c in filtered.columns
                ]
                st.dataframe(
                    filtered[table_cols],
                    hide_index=True,
                    column_config={
                        "model": st.column_config.TextColumn("Mô hình", pinned=True),
                        "family_vi": st.column_config.TextColumn("Nhóm"),
                        "accuracy_pct": st.column_config.ProgressColumn(
                            "Accuracy (Test)", min_value=0.0, max_value=100.0, format="%.2f%%"
                        ),
                        "f1_macro_pct": st.column_config.ProgressColumn(
                            "Macro F1 (Test)", min_value=0.0, max_value=100.0, format="%.2f%%"
                        ),
                        "precision_macro_pct": st.column_config.NumberColumn(
                            "Precision (Macro)", format="%.2f%%"
                        ),
                        "recall_macro_pct": st.column_config.NumberColumn(
                            "Recall (Macro)", format="%.2f%%"
                        ),
                        "f1_weighted_pct": st.column_config.NumberColumn(
                            "Weighted F1", format="%.2f%%"
                        ),
                        "val_f1_pct": st.column_config.NumberColumn("Val Macro F1", format="%.2f%%"),
                        "cv_f1_pct": st.column_config.NumberColumn("CV Macro F1", format="%.2f%%"),
                        "train_seconds": st.column_config.NumberColumn("Thời gian", format="%.2f s"),
                    },
                    alt="Bảng tổng hợp các chỉ số đánh giá mô hình",
                )

            # Unified Per-Model Deep-Dive Inspector
            with st.container(border=True):
                st.markdown("**Phân tích chi tiết theo từng mô hình**")
                inspector_models = df_res.sort_values("f1_macro", ascending=False)["model"].tolist()
                insp_col1, insp_col2 = st.columns([1.4, 1.8], vertical_alignment="bottom")
                with insp_col1:
                    chosen_model = st.selectbox(
                        "Chọn mô hình",
                        options=inspector_models,
                        key="models_detail_selector",
                    )
                with insp_col2:
                    detail_view = (
                        st.segmented_control(
                            "Góc nhìn phân tích",
                            options=["Ma trận nhầm lẫn", "Chỉ số theo từng lớp", "Phân tích lỗi dự đoán"],
                            default="Ma trận nhầm lẫn",
                            key="models_detail_view",
                            width="stretch",
                        )
                        or "Ma trận nhầm lẫn"
                    )

                sel_row = df_res[df_res["model"] == chosen_model].iloc[0]
                sel_slug = model_slug(chosen_model)

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Test Accuracy", f"{sel_row['accuracy'] * 100:.2f}%", border=True, height="stretch")
                s2.metric("Test Macro F1", f"{sel_row['f1_macro'] * 100:.2f}%", border=True, height="stretch")
                s3.metric("Validation Macro F1", f"{sel_row['val_f1_macro'] * 100:.2f}%", border=True, height="stretch")
                s4.metric("Thời gian huấn luyện", format_seconds(sel_row.get("train_seconds")), border=True, height="stretch")

                params_dict = parse_params(sel_row.get("params"))
                if params_dict:
                    param_text = " · ".join(f"`{k}={v}`" for k, v in params_dict.items())
                    st.caption(f"Siêu tham số tối ưu: {param_text}")

                if detail_view == "Ma trận nhầm lẫn":
                    cm_png = OUTPUTS / "confusion_matrices" / f"{sel_slug}.png"
                    cm_csv = OUTPUTS / "confusion_matrices" / f"{sel_slug}.csv"
                    cm_left, cm_right = st.columns([1.3, 1.0], gap="large")
                    with cm_left:
                        if cm_png.is_file():
                            st.image(
                                str(cm_png),
                                width="stretch",
                                alt=f"Ma trận nhầm lẫn tập Test của {chosen_model}",
                            )
                        else:
                            st.info(f"Chưa có tệp ma trận nhầm lẫn cho {chosen_model}.")
                    with cm_right:
                        if cm_csv.is_file():
                            cm_df = load_csv(str(cm_csv), file_mtime(cm_csv), index_col=0)
                            if not cm_df.empty:
                                total_samples = int(cm_df.to_numpy().sum())
                                correct_samples = int(np.trace(cm_df.to_numpy()))
                                wrong_samples = total_samples - correct_samples
                                st.table(
                                    {
                                        "Tổng mẫu tập Test": str(total_samples),
                                        "Dự đoán đúng": f"{correct_samples} ({correct_samples / max(total_samples, 1) * 100:.1f}%)",
                                        "Dự đoán nhầm": f"{wrong_samples} ({wrong_samples / max(total_samples, 1) * 100:.1f}%)",
                                    },
                                    border="horizontal",
                                    alt=f"Thống kê đúng sai của {chosen_model} trên tập Test",
                                )
                                pairs_df = top_confusion_pairs(cm_df, limit=6)
                                if not pairs_df.empty:
                                    st.markdown("**Các cặp nhãn hay bị nhầm nhất**")
                                    st.dataframe(
                                        pairs_df,
                                        hide_index=True,
                                        alt=f"Các cặp nhãn thường nhầm lẫn của {chosen_model}",
                                    )
                                else:
                                    st.caption("Không có mẫu nào bị phân loại nhầm trên tập Test.")

                elif detail_view == "Chỉ số theo từng lớp":
                    rep_path = OUTPUTS / "classification_reports" / f"{sel_slug}.csv"
                    if rep_path.is_file():
                        rep_raw = load_csv(str(rep_path), file_mtime(rep_path), index_col=0)
                        skip_rows = {"accuracy", "macro avg", "weighted avg"}
                        per_class = rep_raw[~rep_raw.index.astype(str).isin(skip_rows)].copy()
                        if not per_class.empty:
                            class_table = pd.DataFrame(
                                {
                                    "Loại": [translated(idx) for idx in per_class.index],
                                    "Nhãn gốc": per_class.index.astype(str),
                                    "Precision (%)": per_class["precision"].astype(float) * 100.0,
                                    "Recall (%)": per_class["recall"].astype(float) * 100.0,
                                    "F1 (%)": per_class["f1-score"].astype(float) * 100.0,
                                    "Mẫu Test": per_class["support"].astype(float).round().astype(int),
                                }
                            ).sort_values("F1 (%)", ascending=False)

                            pc_left, pc_right = st.columns([1.05, 1.2], gap="large")
                            with pc_left:
                                st.altair_chart(
                                    build_per_class_f1_chart(class_table),
                                    alt=f"Biểu đồ F1-score theo từng lớp của {chosen_model}",
                                )
                            with pc_right:
                                st.dataframe(
                                    class_table,
                                    hide_index=True,
                                    column_config={
                                        "Precision (%)": st.column_config.NumberColumn(
                                            "Precision", format="%.2f%%"
                                        ),
                                        "Recall (%)": st.column_config.NumberColumn(
                                            "Recall", format="%.2f%%"
                                        ),
                                        "F1 (%)": st.column_config.ProgressColumn(
                                            "F1-score", min_value=0.0, max_value=100.0, format="%.2f%%"
                                        ),
                                        "Mẫu Test": st.column_config.NumberColumn("Mẫu Test", format="%d"),
                                    },
                                    alt=f"Báo cáo phân loại từng lớp của {chosen_model}",
                                )
                    else:
                        st.info(f"Chưa có tệp classification report cho {chosen_model}.")

                else:
                    err_png = OUTPUTS / "error_galleries" / f"{sel_slug}.png"
                    err_csv = OUTPUTS / "predictions" / f"{sel_slug}_test_errors.csv"
                    has_png = err_png.is_file()
                    has_csv = err_csv.is_file()
                    if not has_png and not has_csv:
                        st.info(f"Chưa có dữ liệu phân tích lỗi cho {chosen_model}.")
                    else:
                        err_left, err_right = st.columns([1.05, 1.25], gap="large") if has_png else (None, st.container())
                        if err_left is not None:
                            with err_left:
                                st.image(
                                    str(err_png),
                                    width="stretch",
                                    alt=f"Lưới ảnh phân loại sai của {chosen_model}",
                                )
                        with err_right:
                            if has_csv:
                                err_df = load_csv(str(err_csv), file_mtime(err_csv))
                                if err_df.empty:
                                    st.caption("Không ghi nhận ảnh phân loại sai trên tập Test.")
                                else:
                                    st.markdown(f"**Chi tiết {len(err_df)} mẫu dự đoán sai trên tập Test**")
                                    display_err = pd.DataFrame(
                                        {
                                            "Tên tệp": err_df["path"].astype(str).map(lambda p: PureWindowsPath(p).name),
                                            "Nhãn đúng": err_df["label"].astype(str).map(bilingual_label),
                                            "Dự đoán sai": err_df["prediction"].astype(str).map(bilingual_label),
                                        }
                                    )
                                    col_cfg: dict[str, Any] = {}
                                    if "confidence" in err_df.columns:
                                        display_err["Độ tin cậy (%)"] = err_df["confidence"].astype(float) * 100.0
                                        col_cfg["Độ tin cậy (%)"] = st.column_config.ProgressColumn(
                                            "Độ tin cậy", min_value=0.0, max_value=100.0, format="%.1f%%"
                                        )
                                    if "top3" in err_df.columns:
                                        display_err["Top-3 mô hình dự đoán"] = err_df["top3"].map(format_top3_cell)
                                    st.dataframe(
                                        display_err,
                                        hide_index=True,
                                        column_config=col_cfg,
                                        alt=f"Danh sách ảnh phân loại sai trên tập Test của {chosen_model}",
                                    )
                            else:
                                st.caption("Chưa có bảng chi tiết lỗi dự đoán cho mô hình này.")


# ===========================================================================
# TAB 3: EXPLORATORY DATA ANALYSIS (EDA)
# ===========================================================================
if tab_eda.open:
    with tab_eda:
        meta_path = OUTPUTS / "eda" / "image_metadata.csv"
        meta_df = load_csv(str(meta_path), file_mtime(meta_path)) if meta_path.is_file() else pd.DataFrame()
        splits_path = DATA / "splits.csv"
        splits_df = load_csv(str(splits_path), file_mtime(splits_path)) if splits_path.is_file() else pd.DataFrame()

        if info:
            split_counts = info.get("split_counts", {})
            n_dup = int(info.get("exact_duplicate_removed", 0))
            n_dmg = len(info.get("damaged_skipped", []))
            if not meta_df.empty and {"width", "height"}.issubset(meta_df.columns):
                med_w = int(meta_df["width"].median())
                med_h = int(meta_df["height"].median())
                res_value = f"{med_w} × {med_h} px"
                formats = meta_df["format"].dropna().value_counts().index.tolist() if "format" in meta_df.columns else []
                res_delta = f"Định dạng: {', '.join(formats[:3])}" if formats else "Từ ảnh gốc"
            else:
                res_value = "Chưa có thống kê"
                res_delta = "Chạy src.eda để tính"

            e1, e2, e3, e4 = st.columns(4)
            e1.metric(
                "Tổng ảnh hợp lệ",
                f"{int(info.get('n_images', 0)):,}",
                delta=f"{info.get('n_classes', 0)} lớp nhãn Kaggle",
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )
            e2.metric(
                "Phân chia Train / Val / Test",
                f"{split_counts.get('train', 0)} / {split_counts.get('validation', 0)} / {split_counts.get('test', 0)}",
                delta="Stratified 70% / 15% / 15%",
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )
            e3.metric(
                "Ảnh trùng đã loại bỏ",
                str(n_dup),
                delta=f"SHA-256 · {n_dmg} ảnh hỏng",
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )
            e4.metric(
                "Kích thước trung vị",
                res_value,
                delta=res_delta,
                delta_color="off",
                delta_arrow="off",
                border=True,
                height="stretch",
            )

        # Class distribution section
        if not splits_df.empty and {"label", "split"}.issubset(splits_df.columns):
            ct = pd.crosstab(splits_df["label"], splits_df["split"])
            for sp in ("train", "validation", "test"):
                if sp not in ct.columns:
                    ct[sp] = 0
            counts_df = pd.DataFrame(
                {
                    "Loại": [translated(lbl) for lbl in ct.index],
                    "Nhãn gốc": ct.index.astype(str),
                    "Train": ct["train"].astype(int).to_numpy(),
                    "Validation": ct["validation"].astype(int).to_numpy(),
                    "Test": ct["test"].astype(int).to_numpy(),
                }
            )
            counts_df["Tổng"] = counts_df["Train"] + counts_df["Validation"] + counts_df["Test"]
            counts_df = counts_df.sort_values("Tổng", ascending=False).reset_index(drop=True)

            with st.container(border=True):
                st.markdown("**Phân bố số lượng ảnh theo lớp và tập dữ liệu**")
                ed_left, ed_right = st.columns([1.3, 1.0], gap="large")
                with ed_left:
                    st.altair_chart(
                        build_eda_split_chart(counts_df),
                        alt="Biểu đồ cột chồng số lượng ảnh Train, Validation, Test theo từng lớp",
                    )
                with ed_right:
                    st.dataframe(
                        counts_df,
                        hide_index=True,
                        column_config={
                            "Train": st.column_config.NumberColumn("Train", format="%d"),
                            "Validation": st.column_config.NumberColumn("Val", format="%d"),
                            "Test": st.column_config.NumberColumn("Test", format="%d"),
                            "Tổng": st.column_config.NumberColumn("Tổng", format="%d"),
                        },
                        alt="Bảng số lượng ảnh theo từng lớp và tập dữ liệu",
                    )

        # Visual EDA artifacts with clean switcher
        with st.container(border=True):
            st.markdown("**Trực quan hóa đặc trưng dữ liệu**")
            eda_view = (
                st.segmented_control(
                    "Chọn biểu đồ EDA",
                    options=["Lưới ảnh mẫu", "Phân bố kích thước ảnh", "Phân bố màu RGB & HSV"],
                    default="Lưới ảnh mẫu",
                    label_visibility="collapsed",
                    key="eda_visual_view",
                    width="content",
                )
                or "Lưới ảnh mẫu"
            )

            eda_files = {
                "Lưới ảnh mẫu": (
                    OUTPUTS / "eda" / "sample_grid.png",
                    "Ảnh mẫu ngẫu nhiên (3 ảnh/lớp) trích từ tập Train của bộ dữ liệu Kaggle.",
                ),
                "Phân bố kích thước ảnh": (
                    OUTPUTS / "eda" / "image_sizes.png",
                    "Phân bố chiều rộng và chiều cao (pixel) trên toàn bộ tập ảnh trước khi đưa vào chuẩn hóa kích thước.",
                ),
                "Phân bố màu RGB & HSV": (
                    OUTPUTS / "eda" / "rgb_hsv_histograms.png",
                    "Histogram trung bình không gian màu RGB và HSV — cơ sở trích xuất đặc trưng màu cho nhóm thuật toán ML cổ điển.",
                ),
            }
            img_path, caption_text = eda_files[eda_view]

            if img_path.is_file():
                if eda_view == "Lưới ảnh mẫu":
                    with st.container(horizontal_alignment="center"):
                        st.image(str(img_path), width=760, alt=eda_view)
                else:
                    st.image(str(img_path), width="stretch", alt=eda_view)
                st.caption(caption_text)
            else:
                st.info(
                    "Chưa có biểu đồ EDA trong `outputs/eda/`. "
                    "Chạy `python -m src.eda --project-dir .` sau bước chuẩn bị dữ liệu."
                )

            if eda_view == "Phân bố kích thước ảnh" and not meta_df.empty:
                st.markdown("**Thống kê mô tả kích thước ảnh**")
                stats_df = pd.DataFrame(
                    [
                        {
                            "Thuộc tính": "Chiều rộng (px)",
                            "Nhỏ nhất": f"{int(meta_df['width'].min()):,}",
                            "Trung vị": f"{int(meta_df['width'].median()):,}",
                            "Trung bình": f"{meta_df['width'].mean():.0f}",
                            "Lớn nhất": f"{int(meta_df['width'].max()):,}",
                        },
                        {
                            "Thuộc tính": "Chiều cao (px)",
                            "Nhỏ nhất": f"{int(meta_df['height'].min()):,}",
                            "Trung vị": f"{int(meta_df['height'].median()):,}",
                            "Trung bình": f"{meta_df['height'].mean():.0f}",
                            "Lớn nhất": f"{int(meta_df['height'].max()):,}",
                        },
                        {
                            "Thuộc tính": "Tỷ lệ khung hình (Rộng / Cao)",
                            "Nhỏ nhất": f"{meta_df['aspect_ratio'].min():.2f}",
                            "Trung vị": f"{meta_df['aspect_ratio'].median():.2f}",
                            "Trung bình": f"{meta_df['aspect_ratio'].mean():.2f}",
                            "Lớn nhất": f"{meta_df['aspect_ratio'].max():.2f}",
                        },
                    ]
                )
                st.dataframe(stats_df, hide_index=True, alt="Bảng thống kê mô tả kích thước ảnh")


# ===========================================================================
# TAB 4: PIPELINE & RUN GUIDE
# ===========================================================================
if tab_guide.open:
    with tab_guide:
        arch_left, arch_right = st.columns(2, gap="medium")
        with arch_left:
            with st.container(border=True, height="stretch"):
                st.markdown("**Nhánh học máy cổ điển (12 mô hình)**")
                st.markdown(
                    """
- **Tiền xử lý ảnh:** Đọc EXIF, chuyển RGB và thu về kích thước `48 × 48`.
- **Trích xuất đặc trưng (`src/features.py`):** Histogram màu RGB (8 bin/kênh) + HSV (16/8/8 bin) chuẩn hóa L1, đặc trưng cạnh HOG (9 hướng, ô `8 × 8`), và đặc trưng kết cấu GLCM (contrast, dissimilarity, homogeneity, energy).
- **Huấn luyện & chọn tham số (`src/train_classical.py`):** Pipeline `StandardScaler` → `SelectKBest (k = 256)` → `RandomizedSearchCV` (3-fold Stratified CV theo Macro F1) chỉ trên tập Train.
- **Đánh giá:** Chọn mô hình trên tập Validation, đo hiệu quả cuối cùng trên tập Test.
                    """
                )
        with arch_right:
            with st.container(border=True, height="stretch"):
                st.markdown("**Nhánh học sâu chuyển giao (MobileNetV2)**")
                st.markdown(
                    """
- **Tiền xử lý & tăng cường (`src/train_mobilenet.py`):** Chuẩn hóa ảnh `224 × 224` theo thống kê ImageNet; áp dụng lật ngang, xoay góc nhẹ (±12°) và biến thiên độ sáng/tương phản chỉ cho tập Train.
- **Kiến trúc:** Sử dụng trọng số `MobileNetV2 ImageNet1K_V1`, thay lớp phân loại tuyến tính cuối tương ứng số lớp mục tiêu.
- **Chiến lược hai giai đoạn:** Huấn luyện lớp đầu (đóng băng backbone), sau đó mở khóa và fine-tune 3 block cuối với `AdamW` và learning rate thấp hơn 100 lần.
- **Lưu checkpoint:** Giữ trọng số có Validation Macro F1 cao nhất, chỉ đánh giá Test một lần duy nhất.
                    """
                )

        with st.container(border=True):
            st.markdown("**Các bước cài đặt và tái lập thực nghiệm**")
            st.markdown(
                f"1. Tải bộ dữ liệu gốc từ [Kaggle]({KAGGLE_URL}) và giải nén.\n"
                "2. Tạo môi trường ảo Python 3.11 và cài đặt thư viện theo `requirements.txt`.\n"
                "3. Chạy toàn bộ quy trình tiền xử lý, EDA, huấn luyện 13 mô hình và xuất báo cáo:"
            )
            st.code(
                'py -3.11 -m venv .venv\n'
                '.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt\n'
                '.\\.venv\\Scripts\\python.exe run_all.py --data-dir "DUONG_DAN_DATASET"\n'
                '.\\.venv\\Scripts\\python.exe validate_deliverables.py\n'
                '.\\.venv\\Scripts\\python.exe -m streamlit run app.py',
                language="powershell",
            )
            st.caption(
                "Để huấn luyện đủ toàn bộ 36 nhãn trong bộ dữ liệu Kaggle, thêm tham số `--classes all` vào lệnh `run_all.py`."
            )

        status_col, env_col = st.columns(2, gap="medium")
        with status_col:
            with st.container(border=True, height="stretch"):
                st.markdown("**Trạng thái kiểm tra bàn giao**")
                check_path = OUTPUTS / "kiem_tra_ban_giao.json"
                check_data = load_json(str(check_path), file_mtime(check_path))
                if check_data and "checks" in check_data:
                    passed = int(check_data.get("checks_passed", 0))
                    total = int(check_data.get("checks_total", len(check_data["checks"])))
                    st.caption(f"Kết quả kiểm tra tự động: {passed}/{total} hạng mục đạt yêu cầu.")
                    rows = [
                        {
                            "Hạng mục": CHECK_LABELS.get(k, k),
                            "Trạng thái": "Đạt" if v.get("status") == "PASS" else "Thiếu",
                        }
                        for k, v in check_data["checks"].items()
                    ]
                    st.dataframe(
                        pd.DataFrame(rows),
                        hide_index=True,
                        alt="Bảng trạng thái kiểm tra 13 hạng mục bàn giao",
                    )
                else:
                    st.caption("Chạy `python validate_deliverables.py` để tạo báo cáo kiểm tra tự động.")

        with env_col:
            with st.container(border=True, height="stretch"):
                st.markdown("**Môi trường thực nghiệm đã ghi nhận**")
                env_path = OUTPUTS / "environment.json"
                env_data = load_json(str(env_path), file_mtime(env_path))
                if env_data:
                    py_ver = str(env_data.get("python", "")).split()[0]
                    env_summary: dict[str, str] = {
                        "Python": py_ver or "—",
                        "Hệ điều hành": str(env_data.get("platform", "—")),
                    }
                    pkgs = env_data.get("packages", {})
                    for pkg_name, pkg_ver in pkgs.items():
                        env_summary[pkg_name] = str(pkg_ver)
                    st.table(
                        env_summary,
                        border="horizontal",
                        alt="Phiên bản Python và các thư viện dùng để huấn luyện",
                    )
                else:
                    st.caption("Chưa có tệp `outputs/environment.json`.")
