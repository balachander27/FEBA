"""FIC -- Feature Importance Classifier.

FIC ranks features with the chi-squared statistic, trains one small classifier
per important feature (each sees only that single feature), and combines their
predictions with a vote weighted by each feature's importance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_selection import chi2
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["FeatureImportanceClassifier"]

_ESTIMATOR_ALIASES = {
    "decision_tree": "decision_tree",
    "decisiontree": "decision_tree",
    "desiciontree": "decision_tree",  # spelling used in the original release
    "svm": "svm",
    "svc": "svm",
    "logistic_regression": "logistic_regression",
    "logisticregression": "logistic_regression",
    "linear_regression": "linear_regression",
    "linearregression": "linear_regression",
}


class FeatureImportanceClassifier(ClassifierMixin, BaseEstimator):
    """Chi-squared weighted ensemble of single-feature classifiers.

    Parameters
    ----------
    threshold : float, default=0.01
        Minimum normalised chi-squared score (scores sum to 1) for a feature to
        get a vote. The highest-scoring feature is always kept.
    estimator : str or sklearn estimator, default="decision_tree"
        Per-feature model: ``"decision_tree"``, ``"svm"``,
        ``"logistic_regression"``, ``"linear_regression"``, or any unfitted
        scikit-learn estimator (it is cloned for each feature).
    control : float, int, str or None, default=None
        Complexity knob passed to the built-in estimators: ``max_depth`` for the
        decision tree, ``gamma`` for the SVM, ``C`` (inverse regularisation
        strength) for logistic regression. Ignored for ``"linear_regression"`` and custom estimators.
    bias : array-like of shape (n_classes,) or None, default=None
        Extra weight added to every vote for each class, in the order of
        ``classes_``. Useful to favour a minority class.
    n_jobs : int or None, default=None
        Passed to ``LinearRegression``.
    random_state : int or None, default=None
        Seed for the built-in estimators that use randomness.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during ``fit``.
    feature_scores_ : ndarray of shape (n_features,)
        Normalised chi-squared score of every feature.
    selected_features_ : ndarray of int
        Indices of the voting features, highest score first.
    estimators_ : list
        Fitted single-feature estimator for each entry of ``selected_features_``.

    Notes
    -----
    The chi-squared test requires non-negative feature values; scale features
    (e.g. with ``MinMaxScaler``) first if needed.
    """

    def __init__(
        self,
        threshold: float = 0.01,
        estimator: str | BaseEstimator = "decision_tree",
        control: float | str | None = None,
        bias: ArrayLike | None = None,
        n_jobs: int | None = None,
        random_state: int | None = None,
    ) -> None:
        self.threshold = threshold
        self.estimator = estimator
        self.control = control
        self.bias = bias
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _make_estimator(self) -> Any:  # noqa: ANN401 -- any scikit-learn estimator
        if not isinstance(self.estimator, str):
            return clone(self.estimator)
        key = _ESTIMATOR_ALIASES.get(self.estimator.lower())
        if key is None:
            msg = (
                f"Unknown estimator {self.estimator!r}; choose from "
                "'decision_tree', 'svm', 'logistic_regression', 'linear_regression'"
            )
            raise ValueError(msg)
        c, rs = self.control, self.random_state
        if key == "decision_tree":
            return DecisionTreeClassifier(max_depth=c, random_state=rs)
        if key == "svm":
            return SVC(gamma="scale" if c is None else c, random_state=rs)
        if key == "logistic_regression":
            return LogisticRegression(C=1.0 if c is None else c, random_state=rs, max_iter=1000)
        return LinearRegression(n_jobs=self.n_jobs)

    def fit(self, X: ArrayLike, y: ArrayLike) -> FeatureImportanceClassifier:
        """Rank features and fit one classifier per selected feature."""
        X_arr: np.ndarray
        y_arr: np.ndarray
        X_arr, y_arr = check_X_y(X, np.ravel(y))
        if (X_arr < 0).any():
            msg = (
                "FeatureImportanceClassifier uses the chi-squared test, which needs "
                "non-negative features; rescale X (e.g. MinMaxScaler) first."
            )
            raise ValueError(msg)

        self._encoder = LabelEncoder().fit(y_arr)
        self.classes_: np.ndarray = self._encoder.classes_
        y_enc = self._encoder.transform(y_arr)
        n_classes = len(self.classes_)

        if self.bias is None:
            self._bias = np.zeros(n_classes)
        else:
            self._bias = np.asarray(self.bias, dtype=float)
            if self._bias.shape != (n_classes,):
                msg = f"bias must have one entry per class ({n_classes}), got {self._bias.shape}"
                raise ValueError(msg)

        scores, _ = chi2(X_arr, y_enc)
        scores = np.nan_to_num(scores, nan=0.0)  # constant features score NaN
        total = scores.sum()
        self.feature_scores_ = scores / total if total > 0 else np.full_like(scores, 1 / len(scores))

        order = np.argsort(-self.feature_scores_, kind="stable")
        keep = order[self.feature_scores_[order] >= self.threshold]
        self.selected_features_ = keep if len(keep) else order[:1]

        self.estimators_ = [self._make_estimator().fit(X_arr[:, [i]], y_enc) for i in self.selected_features_]
        self.n_features_in_ = X_arr.shape[1]
        return self

    def _votes(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self)
        X_arr: np.ndarray = check_array(X)
        if X_arr.shape[1] != self.n_features_in_:
            msg = f"X has {X_arr.shape[1]} features, expected {self.n_features_in_}"
            raise ValueError(msg)

        n_classes = len(self.classes_)
        votes = np.zeros((X_arr.shape[0], n_classes))
        rows = np.arange(X_arr.shape[0])
        for feat, est in zip(self.selected_features_, self.estimators_, strict=True):
            # Regressors predict a class index; round and clip it into range.
            pred = np.clip(np.rint(est.predict(X_arr[:, [feat]])), 0, n_classes - 1).astype(int)
            votes[rows, pred] += self.feature_scores_[feat] + self._bias[pred]
        return votes

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        """Weighted vote total for each class, shape (n_samples, n_classes)."""
        return self._votes(X)

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict the class with the largest weighted vote."""
        return self.classes_[np.argmax(self._votes(X), axis=1)]
