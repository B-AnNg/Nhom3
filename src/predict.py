from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image
import torch
from torchvision import models, transforms

from src.config import CNN_IMAGE_SIZE
from src.features import extract_single_features, normalize_rgb_image


class Predictor:
    def __init__(
        self,
        model_path: str | Path,
        expected_signature: str | None = None,
        class_names: list[str] | None = None,
    ) -> None:
        self.path = Path(model_path).resolve()
        self.threshold: float | None = None
        self.use_tta: bool = False
        self._is_torch = self.path.suffix.lower() == ".pt"

        if self._is_torch:
            payload = torch.load(self.path, map_location="cpu", weights_only=False)
            self._verify_signature(payload.get("dataset_signature_sha256"), expected_signature)
            self.classes: list[str] = list(payload.get("class_names") or class_names or [])
            self.threshold = payload.get("threshold")
            self.use_tta = bool(payload.get("use_tta", False))
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = models.mobilenet_v2(weights=None)
            self.model.classifier[1] = torch.nn.Linear(self.model.classifier[1].in_features, len(self.classes))
            self.model.load_state_dict(payload["state_dict"])
            self.model.to(self.device).eval()
            self.transform = transforms.Compose([
                transforms.Resize(CNN_IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            self.flip_transform = transforms.Compose([
                transforms.Resize(CNN_IMAGE_SIZE),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            payload = joblib.load(self.path)
            self._verify_signature(payload.get("dataset_signature_sha256"), expected_signature)
            self.classes = list(payload.get("class_names") or class_names or [])
            self.threshold = payload.get("threshold")
            self.pipeline = payload["pipeline"]

    @staticmethod
    def _verify_signature(actual: str | None, expected: str | None) -> None:
        if expected and actual and actual != expected:
            raise ValueError("Chữ ký mô hình không khớp với bộ dữ liệu hiện tại.")

    @staticmethod
    def normalize_image(image: Image.Image) -> Image.Image:
        return normalize_rgb_image(image)

    def _to_pil(self, source: str | Path | bytes | Image.Image) -> Image.Image:
        if isinstance(source, Image.Image):
            return normalize_rgb_image(source)
        if isinstance(source, (bytes, bytearray)):
            with Image.open(io.BytesIO(source)) as im:
                return normalize_rgb_image(im)
        with Image.open(source) as im:
            return normalize_rgb_image(im)

    def probabilities(self, source: str | Path | bytes | Image.Image) -> np.ndarray:
        img = self._to_pil(source)
        if self._is_torch:
            with torch.no_grad():
                t1 = self.transform(img).unsqueeze(0).to(self.device)
                p1 = torch.softmax(self.model(t1), dim=1).squeeze(0).cpu().numpy()
                if self.use_tta:
                    t2 = self.flip_transform(img).unsqueeze(0).to(self.device)
                    p2 = torch.softmax(self.model(t2), dim=1).squeeze(0).cpu().numpy()
                    return (p1 + p2) * 0.5
                return p1

        feat = extract_single_features(img).reshape(1, -1)
        if hasattr(self.pipeline, "predict_proba"):
            return self.pipeline.predict_proba(feat)[0]
        scores = self.pipeline.decision_function(feat)[0]
        exp_s = np.exp(scores - np.max(scores))
        return exp_s / exp_s.sum()

    def topk(self, source: str | Path | bytes | Image.Image, k: int = 3) -> list[dict[str, Any]]:
        probs = self.probabilities(source)
        order = np.argsort(-probs, kind="stable")[:k]
        return [
            {
                "label": str(self.classes[idx]),
                "confidence": float(probs[idx]),
                "percentage": round(float(probs[idx] * 100.0), 2),
            }
            for idx in order
        ]


def auto_predictor(project_dir: str | Path = ".") -> Predictor:
    root = Path(project_dir).resolve()
    info = json.loads((root / "data" / "data_info.json").read_text(encoding="utf-8"))
    best = json.loads((root / "models" / "best_model.json").read_text(encoding="utf-8"))
    return Predictor(root / best["checkpoint"], info["data_signature_sha256"], info["class_names"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--project-dir", default=".")
    args = parser.parse_args()
    print(json.dumps(auto_predictor(args.project_dir).topk(args.image, k=3), ensure_ascii=False, indent=2))