from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def read_experiment(
    project_dir: str | Path,
    require_images: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = Path(project_dir).resolve()
    info_path = root / "data" / "data_info.json"
    splits_path = root / "data" / "splits.csv"

    if not info_path.is_file() or not splits_path.is_file():
        raise FileNotFoundError(f"Thiếu dữ liệu thực nghiệm tại: {root / 'data'}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    df = pd.read_csv(splits_path)

    expected_sig = info.get("data_signature_sha256")
    if not expected_sig:
        raise ValueError("data_info.json thiếu chữ ký data_signature_sha256.")

    if "data_signature_sha256" in df.columns and not df["data_signature_sha256"].eq(expected_sig).all():
        raise ValueError("Chữ ký trong splits.csv không khớp data_info.json.")

    if require_images:
        missing = [p for p in df["path"] if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"Thiếu {len(missing)} tệp ảnh gốc (ví dụ: {missing[0]}).")

    return df, info