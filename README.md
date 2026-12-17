# FEBA: FEature Based Analyzer

[![CI](https://github.com/balachander27/FEBA/actions/workflows/ci.yml/badge.svg)](https://github.com/balachander27/FEBA/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/feba)](https://pypi.org/project/feba/)
[![codecov](https://codecov.io/gh/balachander27/FEBA/graph/badge.svg)](https://codecov.io/gh/balachander27/FEBA)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

FEBA has two tools for tabular machine learning:

- **HAT (Histogram Augmentation Technique)** creates synthetic rows from per-feature histograms. Use it to augment a dataset or rebalance its classes.
- **FIC (Feature Importance Classifier)** ranks features by the chi-squared statistic and trains one small model per important feature. It predicts by a vote weighted by importance. It works as a standard scikit-learn estimator.

## Installation

```bash
pip install feba
```

To work on FEBA itself, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quickstart

```python
from sklearn.datasets import load_breast_cancer
from feba import class_balance, FeatureImportanceClassifier

df = load_breast_cancer(as_frame=True).frame.rename(columns={"target": "label"})

# HAT: oversample every class up to the majority class size
balanced = class_balance(df, label_column="label", random_state=0)

# FIC: fit / predict like any scikit-learn classifier
X, y = balanced.drop(columns="label"), balanced["label"]
clf = FeatureImportanceClassifier(threshold=0.02, control=3, random_state=0).fit(X, y)
clf.predict(X[:5])
```

[`examples/quickstart.ipynb`](examples/quickstart.ipynb) walks through a complete example with plots.

## HAT: Histogram Augmentation Technique

```python
class_balance(data, label_column, feature_types=None, *, augment=None, preserve=True, random_state=None)
```

| Argument | Meaning |
|---|---|
| `feature_types` | `"c"` (continuous) or `"d"` (discrete) for each feature column, as a list in column order or a `{column: type}` dict. If you leave it as `None`, float columns are treated as continuous and all other columns as discrete. |
| `augment` | `None` brings every class up to the size of the largest class. An `int` adds that many rows in total, split in proportion to class sizes. A dict `{label: n}` adds `n` rows to each named class. |
| `preserve` | Return the original rows plus the synthetic rows (`True`), or only the synthetic rows (`False`). |

To sample a single feature, use `histogram_sampler(values, n_new, feature_type="c", *, preserve=True, random_state=None)`.

**How it works.** Continuous features start with a histogram whose bin count comes from Doane's rule. HAT proposes new values at bin midpoints and bin centres. It keeps each proposal with a probability that rises with the normalised height of the local bin. It then doubles the number of bins and repeats until it has enough values. Any shortfall is filled by resampling the augmented pool. Discrete features are resampled so that category proportions stay the same.

**Limitations.** HAT samples each feature independently within a class. Each feature's marginal distribution is kept, but correlations between features are not. The acceptance rule also slightly flattens the distribution, so low-density tails get a little more mass than in the original data.

## FIC: Feature Importance Classifier

```python
FeatureImportanceClassifier(
    threshold=0.01, estimator="decision_tree", control=None, bias=None, n_jobs=None, random_state=None
)
```

| Argument | Meaning |
|---|---|
| `threshold` | The minimum normalised chi-squared score a feature needs to get a vote. Scores sum to 1. The top feature is always kept. |
| `estimator` | The model trained on each feature: `"decision_tree"`, `"svm"`, `"logistic_regression"`, `"linear_regression"`, or any unfitted scikit-learn estimator. |
| `control` | A complexity setting for the built-in models: `max_depth` for the tree, `gamma` for the SVM, `C` for logistic regression. |
| `bias` | An extra vote weight for each class, in the order of `classes_`. Use it to favour a minority class. |

After fitting, the model has these attributes: `classes_`, `feature_scores_`, `selected_features_` and `estimators_`. Call `decision_function(X)` to get the weighted vote totals.

The chi-squared test needs non-negative features. If your data has negative values, put a `MinMaxScaler` in front of FIC, for example `make_pipeline(MinMaxScaler(), FeatureImportanceClassifier())`.

## Contributors

Balachander S, Yogesh Chandra Singh Samant, Prahalad Srinivas C G, B Varshin Hariharan

## License

Apache 2.0. See [LICENSE](LICENSE).
