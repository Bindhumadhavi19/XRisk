"""
Classification and regression models for XRisk.

Includes:
- Baseline linear estimators:
  - `LogisticRegressionClassifier`: L2-regularized multinomial/binary logistic
    regression trained with batch gradient descent on standardized features.
  - `RidgeLinearRegressor`: L2-regularized linear regression solved via
    regularized normal equations (Gaussian elimination with partial pivoting).
- Bounded tree ensemble adapters (scikit-learn):
  - `RandomForestClassifierWrapper`, `GradientBoostingClassifierWrapper`
  - `RandomForestRegressorWrapper`, `GradientBoostingRegressorWrapper`
"""

import math
from typing import Any

from app.errors.exceptions import ValidationAPIError


def _softmax(logits: list[float]) -> list[float]:
    max_logit = max(logits)
    exps = [math.exp(max(-60.0, min(60.0, z - max_logit))) for z in logits]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


class LogisticRegressionClassifier:
    """L2-regularized Logistic Regression supporting binary and multiclass targets."""

    model_name = "L2_Logistic_Regression"
    model_family = "linear"

    def __init__(
        self,
        learning_rate: float = 0.25,
        max_iter: int = 350,
        l2_penalty: float = 0.01,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.l2_penalty = l2_penalty
        self.classes_: list[str] = []
        self.weights_: list[list[float]] = []
        self.biases_: list[float] = []

    def fit(
        self, x_train: list[list[float]], y_train: list[Any]
    ) -> "LogisticRegressionClassifier":
        n_samples = len(x_train)
        n_features = len(x_train[0]) if n_samples else 0
        self.classes_ = sorted({str(y) for y in y_train})
        n_classes = len(self.classes_)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}

        self.weights_ = [[0.0] * n_features for _ in range(n_classes)]
        self.biases_ = [0.0] * n_classes

        y_indices = [class_to_idx[str(y)] for y in y_train]
        inv_n = 1.0 / max(1, n_samples)

        for step in range(self.max_iter):
            grad_w = [[0.0] * n_features for _ in range(n_classes)]
            grad_b = [0.0] * n_classes

            for row, target_idx in zip(x_train, y_indices):
                logits = [
                    self.biases_[k]
                    + sum(w_kj * x_j for w_kj, x_j in zip(self.weights_[k], row))
                    for k in range(n_classes)
                ]
                probs = _softmax(logits)
                for k in range(n_classes):
                    err = probs[k] - (1.0 if k == target_idx else 0.0)
                    grad_b[k] += err
                    w_row = grad_w[k]
                    for j, x_j in enumerate(row):
                        w_row[j] += err * x_j

            lr = self.learning_rate / (1.0 + 0.002 * step)
            max_delta = 0.0
            for k in range(n_classes):
                db = grad_b[k] * inv_n
                self.biases_[k] -= lr * db
                for j in range(n_features):
                    dw = (grad_w[k][j] * inv_n) + (self.l2_penalty * self.weights_[k][j])
                    step_val = lr * dw
                    self.weights_[k][j] -= step_val
                    if abs(step_val) > max_delta:
                        max_delta = abs(step_val)

            if max_delta < 1e-5:
                break

        return self

    def predict_proba(self, x_matrix: list[list[float]]) -> list[dict[str, float]]:
        probabilities: list[dict[str, float]] = []
        n_classes = len(self.classes_)
        for row in x_matrix:
            logits = [
                self.biases_[k]
                + sum(w_kj * x_j for w_kj, x_j in zip(self.weights_[k], row))
                for k in range(n_classes)
            ]
            probs = _softmax(logits)
            probabilities.append(
                {self.classes_[k]: round(probs[k], 4) for k in range(n_classes)}
            )
        return probabilities

    def predict(self, x_matrix: list[list[float]]) -> list[str]:
        preds: list[str] = []
        for prob_map in self.predict_proba(x_matrix):
            best_cls = max(prob_map.items(), key=lambda kv: kv[1])[0]
            preds.append(best_cls)
        return preds

    def get_feature_weights(self) -> list[float]:
        """
        Return signed feature weights for explainability.
        For binary classification, returns weights for the positive class (`classes_[1] - classes_[0]`).
        For multiclass, returns the mean absolute weight across classes.
        """
        if not self.weights_:
            return []
        if len(self.classes_) == 2:
            return [
                w1 - w0 for w0, w1 in zip(self.weights_[0], self.weights_[1])
            ]
        n_features = len(self.weights_[0])
        n_classes = len(self.classes_)
        return [
            sum(abs(self.weights_[k][j]) for k in range(n_classes)) / n_classes
            for j in range(n_features)
        ]


def _solve_linear_system(a_matrix: list[list[float]], b_vec: list[float]) -> list[float]:
    """Solve `A x = b` via Gaussian elimination with partial pivoting."""
    n = len(b_vec)
    aug = [list(a_matrix[i]) + [b_vec[i]] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot_val = aug[col][col]
        if abs(pivot_val) < 1e-12:
            pivot_val = 1e-12

        for j in range(col, n + 1):
            aug[col][j] /= pivot_val

        for r in range(n):
            if r != col:
                factor = aug[r][col]
                if factor != 0.0:
                    for j in range(col, n + 1):
                        aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


class RidgeLinearRegressor:
    """L2-regularized Linear Regression (Ridge Regression)."""

    model_name = "Ridge_Linear_Regression"
    model_family = "linear"

    def __init__(self, l2_penalty: float = 0.1) -> None:
        self.l2_penalty = l2_penalty
        self.weights_: list[float] = []
        self.intercept_: float = 0.0

    def fit(
        self, x_train: list[list[float]], y_train: list[float]
    ) -> "RidgeLinearRegressor":
        n_samples = len(x_train)
        n_features = len(x_train[0]) if n_samples else 0
        self.intercept_ = sum(y_train) / max(1, n_samples)
        y_centered = [y - self.intercept_ for y in y_train]

        xtx = [[0.0] * n_features for _ in range(n_features)]
        xty = [0.0] * n_features

        for row, y_val in zip(x_train, y_centered):
            for i in range(n_features):
                x_i = row[i]
                xty[i] += x_i * y_val
                xtx_row = xtx[i]
                for j in range(i, n_features):
                    xtx_row[j] += x_i * row[j]

        for i in range(n_features):
            for j in range(i):
                xtx[i][j] = xtx[j][i]
            xtx[i][i] += self.l2_penalty * max(1, n_samples)

        self.weights_ = _solve_linear_system(xtx, xty)
        return self

    def predict(self, x_matrix: list[list[float]]) -> list[float]:
        return [
            round(
                self.intercept_
                + sum(w_j * x_j for w_j, x_j in zip(self.weights_, row)),
                4,
            )
            for row in x_matrix
        ]

    def get_feature_weights(self) -> list[float]:
        return list(self.weights_)


class _SklearnTreeClassifierAdapter:
    """Shared contract adapter for scikit-learn tree classification ensembles."""

    model_family = "tree"
    model_name = "Tree_Classifier"

    def __init__(self, *, random_state: int = 42) -> None:
        self.random_state = int(random_state)
        self.classes_: list[str] = []
        self.estimator_: Any = None
        self._class_to_idx: dict[str, int] = {}

    def _build_estimator(self) -> Any:
        raise NotImplementedError

    def fit(
        self, x_train: list[list[float]], y_train: list[Any]
    ) -> "_SklearnTreeClassifierAdapter":
        import numpy as np

        if not x_train:
            raise ValueError("Cannot fit classifier on empty training matrix.")

        self.classes_ = sorted({str(y) for y in y_train})
        self._class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        x_np = np.asarray(x_train, dtype=float)
        y_indices = np.asarray([self._class_to_idx[str(y)] for y in y_train], dtype=int)

        estimator = self._build_estimator()
        estimator.fit(x_np, y_indices)
        self.estimator_ = estimator
        return self

    def predict_proba(self, x_matrix: list[list[float]]) -> list[dict[str, float]]:
        import numpy as np

        if self.estimator_ is None:
            raise RuntimeError(f"{self.model_name} must be fitted before calling predict_proba().")

        x_np = np.asarray(x_matrix, dtype=float)
        raw_probs = np.asarray(self.estimator_.predict_proba(x_np), dtype=float)
        est_classes = list(getattr(self.estimator_, "classes_", []))
        idx_lookup = {int(cls_idx): pos for pos, cls_idx in enumerate(est_classes)}

        probabilities: list[dict[str, float]] = []
        for row in raw_probs:
            prob_map: dict[str, float] = {}
            for k, cls_label in enumerate(self.classes_):
                col_pos = idx_lookup.get(k)
                prob_map[cls_label] = (
                    round(float(row[col_pos]), 4) if col_pos is not None else 0.0
                )
            probabilities.append(prob_map)
        return probabilities

    def predict(self, x_matrix: list[list[float]]) -> list[str]:
        preds: list[str] = []
        for prob_map in self.predict_proba(x_matrix):
            best_cls = max(prob_map.items(), key=lambda kv: kv[1])[0]
            preds.append(best_cls)
        return preds

    def get_feature_importances(self) -> list[float]:
        """Return non-directional Gini/impurity importances without linear sign fabrication."""
        if self.estimator_ is None:
            return []
        return [float(v) for v in getattr(self.estimator_, "feature_importances_", [])]


class _SklearnTreeRegressorAdapter:
    """Shared contract adapter for scikit-learn tree regression ensembles."""

    model_family = "tree"
    model_name = "Tree_Regressor"

    def __init__(self, *, random_state: int = 42) -> None:
        self.random_state = int(random_state)
        self.estimator_: Any = None

    def _build_estimator(self) -> Any:
        raise NotImplementedError

    def fit(
        self, x_train: list[list[float]], y_train: list[float]
    ) -> "_SklearnTreeRegressorAdapter":
        import numpy as np

        if not x_train:
            raise ValueError("Cannot fit regressor on empty training matrix.")

        x_np = np.asarray(x_train, dtype=float)
        y_np = np.asarray([float(y) for y in y_train], dtype=float)

        estimator = self._build_estimator()
        estimator.fit(x_np, y_np)
        self.estimator_ = estimator
        return self

    def predict(self, x_matrix: list[list[float]]) -> list[float]:
        import numpy as np

        if self.estimator_ is None:
            raise RuntimeError(f"{self.model_name} must be fitted before calling predict().")

        x_np = np.asarray(x_matrix, dtype=float)
        preds = self.estimator_.predict(x_np)
        return [round(float(val), 4) for val in preds]

    def get_feature_importances(self) -> list[float]:
        """Return non-directional impurity feature importances."""
        if self.estimator_ is None:
            return []
        return [float(v) for v in getattr(self.estimator_, "feature_importances_", [])]


class RandomForestClassifierWrapper(_SklearnTreeClassifierAdapter):
    """Conservative, deterministic Random Forest classifier wrapper."""

    model_name = "Random_Forest_Classifier"

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int = 6,
        min_samples_leaf: int = 2,
        max_features: str | float | int | None = "sqrt",
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        super().__init__(random_state=random_state)
        self.n_estimators = max(10, min(200, int(n_estimators)))
        self.max_depth = max(2, min(12, int(max_depth)))
        self.min_samples_leaf = max(1, min(20, int(min_samples_leaf)))
        self.max_features = max_features
        self.n_jobs = int(n_jobs)

    def _build_estimator(self) -> Any:
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )


class GradientBoostingClassifierWrapper(_SklearnTreeClassifierAdapter):
    """Conservative, deterministic Gradient Boosting classifier wrapper."""

    model_name = "Gradient_Boosting_Classifier"

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        learning_rate: float = 0.08,
        max_depth: int = 3,
        min_samples_leaf: int = 2,
        subsample: float = 1.0,
        random_state: int = 42,
    ) -> None:
        super().__init__(random_state=random_state)
        self.n_estimators = max(10, min(200, int(n_estimators)))
        self.learning_rate = float(learning_rate)
        self.max_depth = max(1, min(6, int(max_depth)))
        self.min_samples_leaf = max(1, min(20, int(min_samples_leaf)))
        self.subsample = float(subsample)

    def _build_estimator(self) -> Any:
        from sklearn.ensemble import GradientBoostingClassifier

        return GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            subsample=self.subsample,
            random_state=self.random_state,
        )


class RandomForestRegressorWrapper(_SklearnTreeRegressorAdapter):
    """Conservative, deterministic Random Forest regressor wrapper."""

    model_name = "Random_Forest_Regressor"

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int = 6,
        min_samples_leaf: int = 2,
        max_features: str | float | int | None = 1.0,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        super().__init__(random_state=random_state)
        self.n_estimators = max(10, min(200, int(n_estimators)))
        self.max_depth = max(2, min(12, int(max_depth)))
        self.min_samples_leaf = max(1, min(20, int(min_samples_leaf)))
        self.max_features = max_features
        self.n_jobs = int(n_jobs)

    def _build_estimator(self) -> Any:
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )


class GradientBoostingRegressorWrapper(_SklearnTreeRegressorAdapter):
    """Conservative, deterministic Gradient Boosting regressor wrapper."""

    model_name = "Gradient_Boosting_Regressor"

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        learning_rate: float = 0.08,
        max_depth: int = 3,
        min_samples_leaf: int = 2,
        subsample: float = 1.0,
        random_state: int = 42,
    ) -> None:
        super().__init__(random_state=random_state)
        self.n_estimators = max(10, min(200, int(n_estimators)))
        self.learning_rate = float(learning_rate)
        self.max_depth = max(1, min(6, int(max_depth)))
        self.min_samples_leaf = max(1, min(20, int(min_samples_leaf)))
        self.subsample = float(subsample)

    def _build_estimator(self) -> Any:
        from sklearn.ensemble import GradientBoostingRegressor

        return GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            subsample=self.subsample,
            random_state=self.random_state,
        )


_CLASSIFICATION_FACTORIES = {
    "logistic_regression": lambda seed: LogisticRegressionClassifier(),
    "l2_logistic_regression": lambda seed: LogisticRegressionClassifier(),
    "random_forest": lambda seed: RandomForestClassifierWrapper(random_state=seed),
    "random_forest_classifier": lambda seed: RandomForestClassifierWrapper(random_state=seed),
    "randomforestclassifier": lambda seed: RandomForestClassifierWrapper(random_state=seed),
    "gradient_boosting": lambda seed: GradientBoostingClassifierWrapper(random_state=seed),
    "gradient_boosting_classifier": lambda seed: GradientBoostingClassifierWrapper(random_state=seed),
    "gradientboostingclassifier": lambda seed: GradientBoostingClassifierWrapper(random_state=seed),
}

_REGRESSION_FACTORIES = {
    "ridge_regression": lambda seed: RidgeLinearRegressor(),
    "ridge_linear_regression": lambda seed: RidgeLinearRegressor(),
    "random_forest": lambda seed: RandomForestRegressorWrapper(random_state=seed),
    "random_forest_regressor": lambda seed: RandomForestRegressorWrapper(random_state=seed),
    "randomforestregressor": lambda seed: RandomForestRegressorWrapper(random_state=seed),
    "gradient_boosting": lambda seed: GradientBoostingRegressorWrapper(random_state=seed),
    "gradient_boosting_regressor": lambda seed: GradientBoostingRegressorWrapper(random_state=seed),
    "gradientboostingregressor": lambda seed: GradientBoostingRegressorWrapper(random_state=seed),
}


def create_model(
    *,
    task_type: str,
    model_type: str | None = None,
    random_state: int = 42,
) -> Any:
    """
    Instantiate an estimator for `task_type` without changing default baseline models
    when `model_type` is omitted.
    """
    normalized = (model_type or "").strip().lower()
    if task_type == "classification":
        key = normalized or "logistic_regression"
        factory = _CLASSIFICATION_FACTORIES.get(key)
        if factory is None:
            raise ValidationAPIError(
                f"Unsupported classification model_type '{model_type}'.",
                details={
                    "model_type": "Supported values: logistic_regression, random_forest, gradient_boosting."
                },
            )
        return factory(int(random_state))

    if task_type == "regression":
        key = normalized or "ridge_regression"
        factory = _REGRESSION_FACTORIES.get(key)
        if factory is None:
            raise ValidationAPIError(
                f"Unsupported regression model_type '{model_type}'.",
                details={
                    "model_type": "Supported values: ridge_regression, random_forest, gradient_boosting."
                },
            )
        return factory(int(random_state))

    raise ValidationAPIError(
        f"Unsupported task_type '{task_type}' for model creation.",
        details={"task_type": "Must be 'classification' or 'regression'."},
    )
