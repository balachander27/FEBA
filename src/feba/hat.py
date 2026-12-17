"""HAT -- Histogram Augmentation Technique.

HAT oversamples tabular data one feature at a time. For a continuous feature it
builds a histogram, then proposes new values at bin centres and bin midpoints,
accepting each proposal with a probability tied to the (normalised) bin height.
The histogram is refined (bins doubled) on every pass until enough values have
been generated. Discrete features are resampled in proportion to the observed
category frequencies.

Because each column is sampled independently, HAT preserves every feature's
marginal distribution within a class but not correlations between features.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

import numpy as np
import pandas as pd

__all__ = ["class_balance", "histogram_sampler"]

logger = logging.getLogger(__name__)

CONTINUOUS = "c"
_MIN_DISTINCT_FOR_HISTOGRAM = 2
DISCRETE = "d"

FeatureTypes: TypeAlias = Sequence[str] | Mapping[str, str] | None
Augment: TypeAlias = bool | int | Mapping[Any, int] | None
RandomState: TypeAlias = int | np.random.Generator | None


def _as_rng(random_state: RandomState) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def _sample_discrete(data: np.ndarray, n_new: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n_new`` values whose category proportions match ``data``."""
    if n_new <= 0:
        return data[:0]
    values, counts = np.unique(data, return_counts=True)
    alloc = np.round(counts * n_new / counts.sum()).astype(int)

    # Rounding can over- or under-shoot; fix the total by frequency-weighted draws.
    diff = n_new - alloc.sum()
    p = counts / counts.sum()
    while diff != 0:
        idx = rng.choice(len(values), p=p)
        if diff > 0:
            alloc[idx] += 1
            diff -= 1
        elif alloc[idx] > 0:
            alloc[idx] -= 1
            diff += 1

    out = np.repeat(values, alloc)
    rng.shuffle(out)
    return out


def _sample_continuous(data: np.ndarray, n_new: int, rng: np.random.Generator, max_iter: int) -> np.ndarray:
    """Generate ``n_new`` values from progressively finer histograms of ``data``."""
    pool = data.astype(float)
    generated: list[np.ndarray] = []
    n_generated = 0
    n_bins = None
    iteration = 0

    while n_generated < 0.7 * n_new and iteration < max_iter:
        iteration += 1
        # First pass uses Doane's rule (robust to skew); later passes double the bins.
        counts, edges = np.histogram(pool, bins="doane" if n_bins is None else n_bins)
        n_bins = len(counts)
        centres = (edges[:-1] + edges[1:]) / 2
        weights = counts / counts.max()
        bin_width = centres[1] - centres[0] if n_bins > 1 else 0.0

        new_vals = []
        for i in range(n_bins - 1):
            x1, y1 = centres[i], weights[i]
            xm, ym = x1 + bin_width / 2, (y1 + weights[i + 1]) / 2
            # Validity check: accept with probability ~ local density.
            if abs(rng.normal(0, 0.5)) <= ym:
                new_vals.append(xm)
            elif abs(rng.normal(0, 0.5)) <= y1:
                new_vals.append(x1)

        batch = np.round(np.asarray(new_vals, dtype=float), 8)
        generated.append(batch)
        pool = np.concatenate([pool, batch])
        n_generated += len(batch)
        n_bins *= 2
        logger.debug("HAT pass %d: %d bins, %d/%d values", iteration, n_bins // 2, n_generated, n_new)

    new = np.concatenate(generated) if generated else np.empty(0)
    if len(new) >= n_new:
        return rng.choice(new, n_new, replace=False)

    # Not enough continuous proposals: top up by resampling the augmented pool.
    logger.debug("HAT top-up: %d values drawn from the augmented pool", n_new - len(new))
    return np.concatenate([new, _sample_discrete(pool, n_new - len(new), rng)])


def histogram_sampler(
    data: Sequence[Any] | np.ndarray,
    n_new: int,
    feature_type: str = CONTINUOUS,
    *,
    preserve: bool = True,
    random_state: RandomState = None,
    max_iter: int = 50,
) -> np.ndarray:
    """Generate ``n_new`` synthetic values that follow the distribution of ``data``.

    Parameters
    ----------
    data : array-like of shape (n_samples,)
        Observed values of a single feature.
    n_new : int
        Number of synthetic values to generate.
    feature_type : {"c", "d"}, default="c"
        ``"c"`` for continuous features (histogram sampling), ``"d"`` for
        discrete/categorical features (frequency-proportional resampling).
    preserve : bool, default=True
        If True, return the original values followed by the synthetic ones;
        otherwise return only the synthetic values.
    random_state : int, numpy.random.Generator or None
        Seed or generator for reproducible output.
    max_iter : int, default=50
        Maximum number of histogram refinement passes for continuous features.

    Returns
    -------
    numpy.ndarray
    """
    if feature_type not in (CONTINUOUS, DISCRETE):
        msg = f"feature_type must be 'c' or 'd', got {feature_type!r}"
        raise ValueError(msg)
    n_new = int(n_new)
    if n_new < 0:
        msg = "n_new must be non-negative"
        raise ValueError(msg)

    arr = np.asarray(data)
    if arr.ndim != 1 or len(arr) == 0:
        msg = "data must be a non-empty 1-D sequence"
        raise ValueError(msg)
    rng = _as_rng(random_state)

    # A continuous column with fewer than two distinct values has no histogram shape.
    if feature_type == CONTINUOUS and len(np.unique(arr)) < _MIN_DISTINCT_FOR_HISTOGRAM:
        feature_type = DISCRETE

    if feature_type == CONTINUOUS:
        new = _sample_continuous(arr, n_new, rng, max_iter)
    else:
        new = _sample_discrete(arr, n_new, rng)

    return np.concatenate([arr, new]) if preserve else new


def _infer_feature_type(series: pd.Series) -> str:
    return CONTINUOUS if pd.api.types.is_float_dtype(series) else DISCRETE


def _resolve_feature_types(features: pd.DataFrame, feature_types: FeatureTypes) -> dict[str, str]:
    cols = list(features.columns)
    if feature_types is None:
        return {c: _infer_feature_type(features[c]) for c in cols}
    if isinstance(feature_types, Mapping):
        missing = set(cols) - set(feature_types)
        if missing:
            msg = f"feature_types is missing columns: {sorted(missing)}"
            raise ValueError(msg)
        return {c: feature_types[c] for c in cols}
    feature_types = list(feature_types)
    if len(feature_types) != len(cols):
        msg = f"feature_types has {len(feature_types)} entries but there are {len(cols)} feature columns"
        raise ValueError(msg)
    return dict(zip(cols, feature_types, strict=True))


def _new_samples_per_class(
    class_counts: pd.Series, augment: Augment, rng: np.random.Generator
) -> dict[Any, int]:
    if augment is None or augment is False:
        # Balance every class up to the majority class.
        return {k: int(class_counts.max() - v) for k, v in class_counts.items()}

    if isinstance(augment, Mapping):
        return {k: int(augment.get(k, 0)) for k in class_counts.index}

    if isinstance(augment, (int, np.integer)) and not isinstance(augment, bool):
        # Add ``augment`` rows in total, split in proportion to current class sizes.
        total = int(augment)
        alloc = (class_counts * total / class_counts.sum()).round().astype(int)
        diff = total - alloc.sum()
        while diff != 0:
            k = rng.choice(alloc.index)
            if diff > 0:
                alloc[k] += 1
                diff -= 1
            elif alloc[k] > 0:
                alloc[k] -= 1
                diff += 1
        return {k: int(v) for k, v in alloc.items()}

    msg = "augment must be None, an int, or a mapping of label -> number of new rows"
    raise TypeError(msg)


def class_balance(
    data: pd.DataFrame,
    label_column: str,
    feature_types: FeatureTypes = None,
    *,
    augment: Augment = None,
    preserve: bool = True,
    random_state: RandomState = None,
) -> pd.DataFrame:
    """Augment or balance a labelled tabular dataset with HAT.

    Parameters
    ----------
    data : pandas.DataFrame
        Dataset containing the features and a label column. It is not modified.
    label_column : str
        Name of the column holding the class labels.
    feature_types : sequence of {"c", "d"}, mapping or None
        Type of each feature column (in column order, excluding the label), or a
        mapping ``{column: type}``. If None, float columns are treated as
        continuous and everything else as discrete.
    augment : None, int or mapping, default=None
        - None: oversample every class up to the size of the largest class.
        - int: add this many rows in total, split in proportion to class sizes.
        - mapping: ``{label: n_new_rows}`` for each class.
    preserve : bool, default=True
        If True, return the original rows plus synthetic rows; otherwise return
        only the synthetic rows.
    random_state : int, numpy.random.Generator or None
        Seed or generator for reproducible output.

    Returns
    -------
    pandas.DataFrame
        Augmented dataset with the same columns as ``data``.
    """
    if label_column not in data.columns:
        msg = f"label column {label_column!r} not found"
        raise KeyError(msg)
    rng = _as_rng(random_state)

    features = data.drop(columns=[label_column])
    types = _resolve_feature_types(features, feature_types)
    bad = {c: t for c, t in types.items() if t not in (CONTINUOUS, DISCRETE)}
    if bad:
        msg = f"feature types must be 'c' or 'd', got {bad}"
        raise ValueError(msg)

    class_counts = data[label_column].value_counts(sort=False)
    n_new = _new_samples_per_class(class_counts, augment, rng)

    parts = []
    for label, group in data.groupby(label_column, sort=True):
        k = n_new.get(label, 0)
        if k == 0 and not preserve:
            continue
        cols = {
            col: histogram_sampler(group[col].to_numpy(), k, types[col], preserve=preserve, random_state=rng)
            for col in features.columns
        }
        part = pd.DataFrame(cols)
        part[label_column] = label
        parts.append(part[data.columns])
        logger.info("class %r: %d original rows, %d synthetic rows", label, len(group), k)

    if not parts:
        return data.iloc[:0].copy()
    return pd.concat(parts, ignore_index=True)
