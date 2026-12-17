"""FEBA: FEature Based Analyzer.

Two tools for tabular data:

- :func:`class_balance` / :func:`histogram_sampler` -- HAT, the Histogram
  Augmentation Technique, for augmenting and class-balancing datasets.
- :class:`FeatureImportanceClassifier` -- FIC, a chi-squared weighted ensemble
  of single-feature classifiers (scikit-learn compatible).
"""

from .fic import FeatureImportanceClassifier
from .hat import class_balance, histogram_sampler

__version__ = "0.1.0"

__all__ = ["FeatureImportanceClassifier", "__version__", "class_balance", "histogram_sampler"]
