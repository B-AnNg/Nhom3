from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.config import CLASSICAL_MODELS, model_slug
from src.experiment_data import read_experiment
from src.features import extract_single_features

MODEL_NAMES = CLASSICAL_MODELS


def _extract_matrix(df: pd.DataFrame, cache_path: Path) -> np.ndarray:
    if cache_path.is_file():
        return joblib.load(cache_path)
    feats = []
    for path_str in df["path"]:
        with Image.open(path_str) as im:
            feats.append(extract_single_features(im))
    X = np.vstack(feats)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(X, cache_path)
    return X


def _build_candidates(seed: int) -> list[tuple[str, object, dict]]:
    return [
        ("Dummy Classifier", DummyClassifier(strategy="most_frequent"), {}),
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=seed), {
            "model__C": [0.1, 1.0, 5.0, 10.0],
        }),
        ("Gaussian Naive Bayes", GaussianNB(), {
            "model__var_smoothing": [1e-9, 1e-7, 1e-5],
        }),
        ("k-Nearest Neighbors", KNeighborsClassifier(), {
            "model__n_neighbors": [3, 5, 7, 11],
            "model__weights": ["uniform", "distance"],
        }),
        ("Linear SVM", LinearSVC(random_state=seed, max_iter=3000), {
            "model__C": [0.05, 0.2, 1.0, 5.0],
        }),
        ("RBF SVM", SVC(kernel="rbf", probability=True, random_state=seed), {
            "model__C": [0.5, 2.0, 10.0],
            "model__gamma": ["scale", "auto"],
        }),
        ("Decision Tree", DecisionTreeClassifier(random_state=seed), {
            "model__max_depth": [8, 14, 20, None],
            "model__min_samples_split": [2, 5, 10],
        }),
        ("Random Forest", RandomForestClassifier(random_state=seed, n_jobs=1), {
            "model__n_estimators": [120, 220],
            "model__max_depth": [12, 20, None],
        }),
        ("AdaBoost", AdaBoostClassifier(random_state=seed), {
            "model__n_estimators": [50, 100, 150],
            "model__learning_rate": [0.3, 0.7, 1.0],
        }),
        ("XGBoost", XGBClassifier(random_state=seed, eval_metric="mlogloss", n_jobs=1), {
            "model__n_estimators": [100, 180],
            "model__max_depth": [4, 6],
            "model__learning_rate": [0.05, 0.15],
        }),
        ("LightGBM", LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1), {
            "model__n_estimators": [100, 180],
            "model__num_leaves": [15, 31],
            "model__learning_rate": [0.05, 0.15],
        }),
        ("MLP Classifier", MLPClassifier(max_iter=400, early_stopping=True, random_state=seed), {
            "model__hidden_layer_sizes": [(128,), (256, 128)],
            "model__alpha": [1e-4, 1e-3],
        }),
    ]


def train(
    project_dir: str | Path = ".",
    search_iter: int = 3,
    folds: int = 3,
    jobs: int = 2,
) -> pd.DataFrame:
    root = Path(project_dir).resolve()
    models_dir = root / "models"
    outputs_dir = root / "outputs"
    cv_dir = outputs_dir / "cv_search"
    models_dir.mkdir(parents=True, exist_ok=True)
    cv_dir.mkdir(parents=True, exist_ok=True)

    df, info = read_experiment(root, require_images=True)
    sig = info["data_signature_sha256"]
    seed = int(info.get("seed", 42))
    class_names: list[str] = info["class_names"]

    X_all = _extract_matrix(df, outputs_dir / "cache" / f"features_{sig[:12]}.joblib")
    y_all = df["class_id"].to_numpy(dtype=np.int64)

    train_mask = df["split"].eq("train").to_numpy()
    val_mask = df["split"].eq("validation").to_numpy()
    test_mask = df["split"].eq("test").to_numpy()

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]

    k_best = min(256, X_train.shape[1])
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    rows = []
    best_classical_score = -1.0
    best_classical_path: Path | None = None

    for name, estimator, param_grid in _build_candidates(seed):
        slug = model_slug(name)
        t0 = time.perf_counter()
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("select", SelectKBest(score_func=f_classif, k=k_best)),
            ("model", estimator),
        ])

        if param_grid:
            n_combos = int(np.prod([len(v) for v in param_grid.values()]))
            search = RandomizedSearchCV(
                pipe,
                param_distributions=param_grid,
                n_iter=min(search_iter, n_combos),
                scoring="f1_macro",
                cv=cv,
                n_jobs=jobs,
                random_state=seed,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            cv_f1 = float(search.best_score_)
            best_params = json.dumps(search.best_params_, default=str)
            pd.DataFrame(search.cv_results_).to_csv(cv_dir / f"{slug}.csv", index=False)
        else:
            pipe.fit(X_train, y_train)
            best_pipe = pipe
            cv_f1 = float(f1_score(y_train, best_pipe.predict(X_train), average="macro", zero_division=0))
            best_params = "{}"

        elapsed = time.perf_counter() - t0
        val_pred = best_pipe.predict(X_val)
        test_pred = best_pipe.predict(X_test)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))

        ckpt_path = models_dir / f"{slug}.joblib"
        joblib.dump(
            {
                "pipeline": best_pipe,
                "class_names": class_names,
                "dataset_signature_sha256": sig,
                "model_name": name,
                "val_f1_macro": val_f1,
            },
            ckpt_path,
        )
        if val_f1 > best_classical_score:
            best_classical_score = val_f1
            best_classical_path = ckpt_path

        rows.append({
            "model": name,
            "family": "classical",
            "accuracy": float(accuracy_score(y_test, test_pred)),
            "precision_macro": float(precision_score(y_test, test_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, test_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
            "precision_weighted": float(precision_score(y_test, test_pred, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y_test, test_pred, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(y_test, test_pred, average="weighted", zero_division=0)),
            "val_f1_macro": val_f1,
            "cv_f1_macro": cv_f1,
            "train_seconds": round(elapsed, 3),
            "params": best_params,
            "data_signature_sha256": sig,
        })
        print(f"[classical] {name:22s} | Val F1: {val_f1:.4f} | Test F1: {rows[-1]['f1_macro']:.4f}")

    if best_classical_path is not None:
        (models_dir / "model.joblib").write_bytes(best_classical_path.read_bytes())

    res_df = pd.DataFrame(rows)
    res_df.to_csv(outputs_dir / "results_classical.csv", index=False, encoding="utf-8")
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--search-iter", type=int, default=3)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    train(args.project_dir, args.search_iter, args.folds, args.jobs)