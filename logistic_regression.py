"""
Logistic Regression --- From Scratch & with sklearn
===================================================

A complete, polished implementation covering:
  1. Sigmoid, log-loss, predict, gradient, gradient descent
  2. A full LogisticRegression class (from scratch) with L2 regularisation
  3. sklearn comparison on synthetic data
  4. Decision-boundary visualisation
  5. AUC / ROC from scratch
  6. Real-world wine-quality example
  7. Regularisation path analysis (C hyperparameter)
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
np.random.seed(42)

# ----------------------------------------------------------------------
# 1  Core building blocks
# ----------------------------------------------------------------------


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def log_loss(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Binary cross-entropy loss."""
    eps = 1e-15
    y_hat = np.clip(y_hat, eps, 1 - eps)
    return float(np.mean(-y * np.log(y_hat) - (1 - y) * np.log(1 - y_hat)))


def predict_proba(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Linear model -> sigmoid -> probabilities."""
    return sigmoid(X @ w)


def gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float = 0.0) -> np.ndarray:
    """
    Gradient of the *regularised* log-loss w.r.t. weights.

    Parameters
    ----------
    lam : float
        L2 regularisation strength (lam).  0 = no regularisation.
    """
    y_hat = predict_proba(X, w)
    grad = X.T @ (y_hat - y) / len(X)
    if lam > 0:
        grad += lam * w  # L2 penalty (bias usually excluded --- see fit())
    return grad


# ----------------------------------------------------------------------
# 2  LogisticRegression class (from scratch)
# ----------------------------------------------------------------------


class LogisticRegressionScratch:
    """Logistic regression trained via gradient descent.

    Parameters
    ----------
    lr : float
        Learning rate (eta).
    max_iter : int
        Number of gradient-descent iterations.
    lam : float
        L2 regularisation strength.  Set to 0 for no regularisation.
    fit_intercept : bool
        If True, a bias term (column of ones) is prepended to X.
    """

    def __init__(
        self,
        lr: float = 0.1,
        max_iter: int = 1000,
        lam: float = 0.0,
        fit_intercept: bool = True,
    ):
        self.lr = lr
        self.max_iter = max_iter
        self.lam = lam
        self.fit_intercept = fit_intercept
        self.w: np.ndarray | None = None
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegressionScratch:
        """Learn weights by minimising regularised log-loss."""
        X, y = self._prepare(X, y)
        n, d = X.shape
        self.w = np.random.randn(d) * 0.01
        self.loss_history = []

        for i in range(self.max_iter):
            y_hat = predict_proba(X, self.w)
            loss = log_loss(y, y_hat)
            self.loss_history.append(loss)

            g = gradient(X, y, self.w, self.lam)
            #  exclude bias from regularisation if fit_intercept
            if self.fit_intercept:
                g[0] -= self.lam * self.w[0]  # undo L2 on bias
            self.w -= self.lr * g

            if i > 0 and abs(self.loss_history[-2] - loss) < 1e-7:
                break

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class-1 probabilities."""
        X = self._add_intercept(X) if self.fit_intercept else X
        return predict_proba(X, self.w)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary class labels."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))

    def _prepare(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if self.fit_intercept:
            X = self._add_intercept(X)
        return X, y

    @staticmethod
    def _add_intercept(X: np.ndarray) -> np.ndarray:
        return np.c_[np.ones(X.shape[0]), X]


# ----------------------------------------------------------------------
# 3  AUC / ROC from scratch
# ----------------------------------------------------------------------


def auc_roc_scratch(probabilities: list[float], labels: list[int]) -> float:
    """Compute Area Under the ROC Curve without sklearn."""
    data = pd.DataFrame({"prob": probabilities, "y": labels})
    thresholds = sorted(data["prob"].unique(), reverse=True)

    tpr_list, fpr_list = [], []
    for thresh in thresholds:
        data["pred"] = (data["prob"] >= thresh).astype(int)
        tn = ((data["y"] == 0) & (data["pred"] == 0)).sum()
        fp = ((data["y"] == 0) & (data["pred"] == 1)).sum()
        fn = ((data["y"] == 1) & (data["pred"] == 0)).sum()
        tp = ((data["y"] == 1) & (data["pred"] == 1)).sum()

        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        tpr_list.append(tpr)
        fpr_list.append(fpr)

    auroc = float(np.trapezoid(tpr_list, fpr_list))
    return round(auroc, 2)


# ----------------------------------------------------------------------
# 4  Visualisation helpers
# ----------------------------------------------------------------------


def plot_decision_boundary(
    X: np.ndarray,
    y: np.ndarray,
    model,
    ax: plt.Axes | None = None,
    title: str = "Decision Boundary",
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3, cmap="bwr")
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap="bwr", edgecolors="k", linewidth=0.5)
    ax.set_title(title)
    ax.legend(*scatter.legend_elements(), title="Class")
    return ax


def plot_loss(loss_history: list[float], ax: plt.Axes | None = None) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(loss_history)
    ax.set_title("Training Loss vs Iteration")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Log-Loss")


def plot_roc(y_true: np.ndarray, y_proba: np.ndarray, ax: plt.Axes | None = None) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    return ax


# ----------------------------------------------------------------------
# 5  Demo on synthetic data
# ----------------------------------------------------------------------


def demo_synthetic():
    print("=" * 60)
    print("5  SYNTHETIC DATA --- Scratch vs sklearn")
    print("=" * 60)

    X, y = make_classification(
        n_samples=500,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=14,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- from scratch ---
    model_scratch = LogisticRegressionScratch(lr=0.1, max_iter=1000, lam=0.0)
    model_scratch.fit(X_train, y_train)
    acc_train = model_scratch.score(X_train, y_train)
    acc_test = model_scratch.score(X_test, y_test)
    print(f"  Scratch  ->  Train: {acc_train:.3f}   Test: {acc_test:.3f}")

    # --- sklearn ---
    model_sk = SklearnLR(C=1e9, solver="lbfgs")  # very large C ~= no regularisation
    model_sk.fit(X_train, y_train)
    acc_sk_train = model_sk.score(X_train, y_train)
    acc_sk_test = model_sk.score(X_test, y_test)
    print(f"  sklearn   ->  Train: {acc_sk_train:.3f}   Test: {acc_sk_test:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    plot_decision_boundary(X, y, model_scratch, axes[0], "Scratch --- Boundary")
    plot_decision_boundary(X, y, model_sk, axes[1], "sklearn --- Boundary")
    plot_loss(model_scratch.loss_history, axes[2])
    fig.suptitle("Synthetic Data (2 features)", fontsize=14)
    fig.tight_layout()
    fig.savefig("synthetic_demo.png", dpi=150)
    plt.close()
    print("  -> saved  synthetic_demo.png\n")


# ----------------------------------------------------------------------
# 6  Regularisation path (C / lam sweep)
# ----------------------------------------------------------------------


def demo_regularisation_path():
    print("=" * 60)
    print("6  REGULARISATION PATH --- effect of C")
    print("=" * 60)

    X_train = np.array(
        [[44, 15], [75, 17], [30, 50], [41, 89], [15, 3], [36, 7], [46, 22], [96, 13], [85, 5], [81, 35]]
    )
    y_train = np.array([1, 1, 1, 0, 1, 1, 0, 1, 0, 0])
    X_test = np.array(
        [[61, 64], [40, 91], [67, 22], [81, 13], [50, 85], [30, 49], [35, 10], [49, 76], [50, 65], [56, 2]]
    )
    y_test = np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 1])

    C_values = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
    train_errs, test_errs = [], []

    for C in C_values:
        clf = SklearnLR(C=C, solver="lbfgs")
        clf.fit(X_train, y_train)
        train_errs.append(round(1.0 - clf.score(X_train, y_train), 2))
        test_errs.append(round(1.0 - clf.score(X_test, y_test), 2))

    print(f"  C          {[f'{c:>7}' for c in C_values]}")
    print(f"  Train err  {train_errs}")
    print(f"  Test  err  {test_errs}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogx(C_values, train_errs, "o-", label="Train error")
    ax.semilogx(C_values, test_errs, "s--", label="Test error")
    ax.set_xlabel("C (regularisation inverse)")
    ax.set_ylabel("Error rate")
    ax.set_title("Regularisation Path --- Effect of C")
    ax.legend()
    fig.tight_layout()
    fig.savefig("regularisation_path.png", dpi=150)
    plt.close()
    print("  -> saved  regularisation_path.png\n")


# ----------------------------------------------------------------------
# 7  Wine-quality prediction
# ----------------------------------------------------------------------


def demo_wine_quality():
    print("=" * 60)
    print("7  WINE QUALITY PREDICTION (3 features)")
    print("=" * 60)

    X_train = np.array(
        [
            [44, 20, 5],
            [53, 44, 42],
            [71, 82, 18],
            [84, 67, 69],
            [79, 55, 1],
            [5, 97, 79],
            [73, 51, 60],
            [95, 45, 69],
            [79, 3, 64],
            [56, 94, 50],
            [32, 60, 74],
            [21, 54, 23],
            [72, 1, 22],
            [96, 4, 92],
            [98, 74, 3],
        ]
    )
    y_train = np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1])
    X_test = np.array([[94, 31, 74], [7, 48, 18], [19, 67, 18], [30, 88, 1], [87, 35, 36]])

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # from scratch
    model = LogisticRegressionScratch(lr=0.5, max_iter=2000, lam=0.01)
    model.fit(X_train_scaled, y_train)
    preds_scratch = model.predict(X_test_scaled)
    acc_scratch = model.score(X_train_scaled, y_train)

    print(f"  Scratch    Train acc: {acc_scratch:.3f}")
    print(f"  Scratch    Test preds:  {preds_scratch}")

    # sklearn
    clf = SklearnLR(C=100, solver="lbfgs")
    clf.fit(X_train_scaled, y_train)
    preds_sk = clf.predict(X_test_scaled)
    acc_sk = clf.score(X_train_scaled, y_train)

    print(f"  sklearn    Train acc:  {acc_sk:.3f}")
    print(f"  sklearn    Test preds: {preds_sk}")
    print()


# ----------------------------------------------------------------------
# 8  AUC / ROC from scratch vs sklearn
# ----------------------------------------------------------------------


def demo_auc():
    print("=" * 60)
    print("8  AUC / ROC --- from scratch vs sklearn")
    print("=" * 60)

    probab = [0.64, 0.01, 0.22, 0.44, 0.02, 0.64, 0.87, 0.0, 0.06, 0.8]
    labels = [1, 0, 1, 1, 0, 0, 1, 1, 0, 0]

    auroc_scratch = auc_roc_scratch(probab, labels)
    auroc_sklearn = round(roc_auc_score(labels, probab), 2)

    print(f"  AUC (scratch) = {auroc_scratch}")
    print(f"  AUC (sklearn) = {auroc_sklearn}")

    fig, ax = plt.subplots(figsize=(6, 5))
    fpr_sk, tpr_sk, _ = roc_curve(labels, probab)
    ax.plot(fpr_sk, tpr_sk, label=f"sklearn AUC = {auroc_sklearn:.2f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig("roc_curve.png", dpi=150)
    plt.close()
    print("  -> saved  roc_curve.png\n")


# ----------------------------------------------------------------------
# 9  Accuracy metric from scratch
# ----------------------------------------------------------------------


def accuracy_scratch(actual: list, predicted: list) -> float:
    correct = sum(1 for a, p in zip(actual, predicted) if a == p)
    return (correct / len(actual)) * 100


def demo_accuracy():
    print("=" * 60)
    print("9  ACCURACY METRIC (from scratch)")
    print("=" * 60)
    actual = [1, 0, 2]
    predicted = [1, 0, 1]
    acc = accuracy_scratch(actual, predicted)
    print(f"  Accuracy: {acc:.2f}%\n")


# ----------------------------------------------------------------------
# 10  Run everything
# ----------------------------------------------------------------------


if __name__ == "__main__":
    demo_synthetic()
    demo_regularisation_path()
    demo_wine_quality()
    demo_auc()
    demo_accuracy()
    print("All demos complete.  Check the saved .png files for plots.")
