"""Smoke test nội bộ cho feature extractor; KHÔNG thay cho dữ liệu/thực nghiệm Kaggle."""
import numpy as np
from PIL import Image
from src.features import FruitFeatureExtractor


def test_feature_deterministic():
    img = Image.new('RGB', (100, 70), (180, 50, 80))
    extractor = FruitFeatureExtractor()
    x = extractor.transform([img, img])
    assert x.shape[0] == 2 and x.shape[1] > 900
    assert x.dtype == np.float32
    assert np.isfinite(x).all()
    assert np.allclose(x[0], x[1])


def test_feature_numpy():
    arr = np.zeros((40, 60, 3), dtype=np.uint8)
    x = FruitFeatureExtractor().transform_one(arr)
    assert len(x) > 900 and np.isfinite(x).all()
