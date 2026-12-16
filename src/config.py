from __future__ import annotations

DEFAULT_CLASSES: list[str] = [
    "apple", "banana", "bell pepper", "carrot", "cucumber",
    "mango", "orange", "potato", "tomato", "watermelon",
]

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

CLASSICAL_MODELS: list[str] = list(CLASSICAL_SLUGS.values())
CLASSICAL_IMAGE_SIZE: tuple[int, int] = (48, 48)
CNN_IMAGE_SIZE: tuple[int, int] = (224, 224)


def model_slug(name: str) -> str:
    if name == "MobileNet tinh chỉnh":
        return "mobilenet_refined"
    return name.lower().replace("-", "_").replace(" ", "_")