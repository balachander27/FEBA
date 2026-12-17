# Changelog

## 0.1.0

This is the first packaged release. The code from `HAT.py` and `FIC.py` was moved into an installable `feba` package with tests and CI.

### Breaking changes
- FEBA now needs Python 3.10 or newer.
- In `class_balance` and `histogram_sampler`, `augment`, `preserve` and `random_state` must now be passed by keyword.
- Imports now come from the package: `from feba import class_balance, histogram_sampler, FeatureImportanceClassifier`.
- `FeatureClassifier` is renamed `FeatureImportanceClassifier`. Two arguments are renamed: `reqAcc` → `threshold` and `classifier` → `estimator`. Estimator names are now snake_case. The old `"DesicionTree"` spelling still works.
- `class_balance(..., cd=...)` is renamed `feature_types=`. It is optional now, because types can be inferred.
- `FeatureImportanceClassifier.predict` returns the original class labels. It used to return integer indices.

### Fixed
- HAT works on pandas 2+. It used `DataFrame.iteritems`, which pandas removed.
- `class_balance(augment=<int>)` failed because it referred to a global `df`.
- `class_balance` no longer changes the DataFrame you pass in.
- The discrete sampler no longer crashes when asked for more values than the source data has.
- Continuous columns with a single constant value no longer break the histogram step.
- FIC works on scikit-learn 1.2+. Before, `SVC(gamma=None)` raised an error and `penalty=None` turned off regularisation without warning.
- `linear_regression` predictions are rounded and clipped to valid class indices. Before, they could index outside the vote array.
- Chi-squared scores are normalised to sum to 1 again, as in the original notebook. Without this, the default `threshold=0.01` did nothing.
- If no feature reached the threshold, FIC used to predict class 0 for everything. Now the top feature is always kept.
- Calling `fit` again no longer adds to the feature list from the previous fit.
- Each single-feature model now trains on all of the training data. Before, it trained on an unused random 67% split.

### Added
- Reproducible results with `random_state`.
- scikit-learn compatibility (`BaseEstimator`/`ClassifierMixin`). FIC works with `Pipeline`, `GridSearchCV`, `cross_val_score` and `clone`.
- Custom per-feature estimators, a `decision_function` method, and input validation with clear error messages.
- Progress messages go through `logging` instead of `print`.
- Full type hints, checked by `mypy --strict`. The package ships a `py.typed` marker.
- Linting with every ruff rule switched on, plus a short list of documented exceptions.
- A pytest suite with branch coverage (at least 90% required) and Codecov reporting.
- GitHub Actions CI: tests on Python 3.10, 3.12 and 3.14 on Linux, and 3.13 on macOS and Windows; lint and type-check jobs; build checks.
- A tag-triggered release workflow that publishes to TestPyPI, then PyPI, using trusted publishing.
- pre-commit hooks and pixi environments and tasks.
- An executed quickstart notebook.
