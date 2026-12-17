import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from feba import FeatureImportanceClassifier


@pytest.fixture
def iris():
    return load_iris(return_X_y=True)


@pytest.mark.parametrize("estimator", ["decision_tree", "svm", "logistic_regression", "linear_regression"])
def test_builtin_estimators_fit_and_predict(iris, estimator):
    X, y = iris
    clf = FeatureImportanceClassifier(estimator=estimator, random_state=0).fit(X, y)
    assert clf.score(X, y) > 0.8


def test_string_labels_and_attributes(iris):
    X, y = iris
    names = np.array(["setosa", "versicolor", "virginica"])[y]
    clf = FeatureImportanceClassifier(control=3, random_state=0).fit(X, names)
    assert set(clf.predict(X)) <= set(names)
    assert np.isclose(clf.feature_scores_.sum(), 1)
    assert len(clf.estimators_) == len(clf.selected_features_)
    assert clf.decision_function(X).shape == (len(X), 3)


def test_threshold_keeps_at_least_one_feature(iris):
    X, y = iris
    clf = FeatureImportanceClassifier(threshold=2.0).fit(X, y)
    assert len(clf.selected_features_) == 1


def test_column_vector_y_accepted(iris):
    X, y = iris
    FeatureImportanceClassifier().fit(X, y.reshape(-1, 1))


def test_custom_estimator_and_sklearn_tools():
    X, y = load_breast_cancer(return_X_y=True)
    clf = FeatureImportanceClassifier(estimator=KNeighborsClassifier(5))
    pipe = make_pipeline(MinMaxScaler(), clf)
    assert cross_val_score(pipe, X, y, cv=3).mean() > 0.85
    clone(clf)


def test_bias_shifts_predictions():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, _ = train_test_split(X, y, random_state=0)
    base = FeatureImportanceClassifier(control=2, random_state=0).fit(Xtr, ytr)
    biased = FeatureImportanceClassifier(control=2, bias=[0, 0.5], random_state=0).fit(Xtr, ytr)
    assert (biased.predict(Xte) == 1).sum() >= (base.predict(Xte) == 1).sum()


def test_refit_does_not_accumulate(iris):
    X, y = iris
    clf = FeatureImportanceClassifier().fit(X, y)
    n = len(clf.selected_features_)
    clf.fit(X, y)
    assert len(clf.selected_features_) == n


def test_errors(iris):
    X, y = iris
    with pytest.raises(ValueError, match="non-negative"):
        FeatureImportanceClassifier().fit(X - 10, y)
    with pytest.raises(ValueError, match="bias"):
        FeatureImportanceClassifier(bias=[1, 2]).fit(X, y)
    with pytest.raises(ValueError, match="Unknown estimator"):
        FeatureImportanceClassifier(estimator="forest").fit(X, y)
    with pytest.raises(ValueError, match="features"):
        FeatureImportanceClassifier().fit(X, y).predict(X[:, :2])
