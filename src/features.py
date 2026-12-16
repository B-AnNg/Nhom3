from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import graycomatrix, graycoprops, hog

from src.config import CLASSICAL_IMAGE_SIZE


def normalize_rgb_image(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB")


def extract_single_features(image: Image.Image) -> np.ndarray:
    rgb_img = normalize_rgb_image(image).resize(CLASSICAL_IMAGE_SIZE, Image.Resampling.BILINEAR)
    rgb = np.asarray(rgb_img, dtype=np.uint8)

    # 1. RGB histogram (8 bins/kênh -> 24 chiều)
    rgb_hists = []
    for ch in range(3):
        hist = cv2.calcHist([rgb], [ch], None, [8], [0, 256]).flatten()
        rgb_hists.append(hist / (hist.sum() + 1e-8))

    # 2. HSV histogram (16/8/8 bins -> 32 chiều)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv_hists = []
    for ch, bins, ranges in [(0, 16, [0, 180]), (1, 8, [0, 256]), (2, 8, [0, 256])]:
        hist = cv2.calcHist([hsv], [ch], None, [bins], ranges).flatten()
        hsv_hists.append(hist / (hist.sum() + 1e-8))

    # 3. HOG (9 hướng, ô 8x8 -> 900 chiều trên ảnh 48x48)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hog_feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    # 4. GLCM (4 thuộc tính x 4 góc -> 16 chiều)
    gray_q = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_q,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_feats = [
        graycoprops(glcm, prop).flatten()
        for prop in ("contrast", "dissimilarity", "homogeneity", "energy")
    ]

    return np.concatenate([*rgb_hists, *hsv_hists, hog_feat, *glcm_feats]).astype(np.float32)