import numpy as np
import pandas as pd
import pytest

from feba import class_balance, histogram_sampler


@pytest.fixture
def imbalanced():
    rng = np.random.default_rng(0)
    n = {"a": 100, "b": 30, "c": 8}
    frames = []
    for label, k in n.items():
        frames.append(
            pd.DataFrame(
                {
                    "x": rng.normal(5, 1, k),
                    "y": rng.gamma(2, 2, k),
                    "cat": rng.integers(0, 3, k),
                    "label": label,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_sampler_continuous_count_and_range():
    data = np.random.default_rng(1).normal(0, 1, 200)
    out = histogram_sampler(data, 150, "c", preserve=False, random_state=0)
    assert out.shape == (150,)
    assert out.min() >= data.min() - 1
    assert out.max() <= data.max() + 1


def test_sampler_preserve_prepends_original():
    data = np.arange(10, dtype=float)
    out = histogram_sampler(data, 5, "c", preserve=True, random_state=0)
    assert len(out) == 15
    np.testing.assert_array_equal(out[:10], data)


def test_sampler_discrete_keeps_categories_and_proportions():
    data = np.array([0] * 80 + [1] * 20)
    out = histogram_sampler(data, 1000, "d", preserve=False, random_state=0)
    assert set(out) <= {0, 1}
    assert len(out) == 1000
    assert abs((out == 0).mean() - 0.8) < 0.01


def test_sampler_discrete_more_than_available_does_not_crash():
    out = histogram_sampler([1, 2, 3], 50, "d", preserve=False, random_state=0)
    assert len(out) == 50


def test_sampler_constant_continuous_column():
    out = histogram_sampler([2.5] * 6, 10, "c", preserve=False, random_state=0)
    assert len(out) == 10
    assert np.all(out == 2.5)


def test_sampler_zero_and_bad_args():
    assert len(histogram_sampler([1.0, 2.0, 3.0], 0, preserve=False)) == 0
    with pytest.raises(ValueError, match="feature_type"):
        histogram_sampler([1.0, 2.0], 3, "x")
    with pytest.raises(ValueError, match="non-empty"):
        histogram_sampler([], 3)
    with pytest.raises(ValueError, match="non-negative"):
        histogram_sampler([1.0, 2.0], -1)


def test_sampler_reproducible():
    data = np.random.default_rng(2).exponential(1, 100)
    a = histogram_sampler(data, 60, random_state=42)
    b = histogram_sampler(data, 60, random_state=42)
    np.testing.assert_array_equal(a, b)


def test_class_balance_equalises_classes(imbalanced):
    before = imbalanced.copy()
    out = class_balance(imbalanced, "label", ["c", "c", "d"], random_state=0)
    assert out["label"].value_counts().to_dict() == {"a": 100, "b": 100, "c": 100}
    assert list(out.columns) == list(imbalanced.columns)
    pd.testing.assert_frame_equal(imbalanced, before)  # input untouched


def test_class_balance_infers_types(imbalanced):
    out = class_balance(imbalanced, "label", random_state=0)
    assert set(out["cat"].unique()) <= set(imbalanced["cat"].unique())


def test_class_balance_int_augment(imbalanced):
    out = class_balance(imbalanced, "label", augment=69, preserve=False, random_state=0)
    assert len(out) == 69
    counts = out["label"].value_counts()
    assert counts["a"] > counts["b"] > counts["c"]  # proportional to class size


def test_class_balance_dict_augment(imbalanced):
    out = class_balance(imbalanced, "label", augment={"c": 12}, preserve=False, random_state=0)
    assert out["label"].value_counts().to_dict() == {"c": 12}


def test_class_balance_validation(imbalanced):
    with pytest.raises(KeyError):
        class_balance(imbalanced, "nope")
    with pytest.raises(ValueError, match="entries"):
        class_balance(imbalanced, "label", ["c", "c"])
    with pytest.raises(ValueError, match="missing columns"):
        class_balance(imbalanced, "label", {"x": "c"})
    with pytest.raises(ValueError, match="must be 'c' or 'd'"):
        class_balance(imbalanced, "label", ["c", "c", "z"])
    with pytest.raises(TypeError):
        class_balance(imbalanced, "label", augment="lots")


def test_class_balance_dict_feature_types(imbalanced):
    types = {"x": "c", "y": "c", "cat": "d"}
    out = class_balance(imbalanced, "label", types, random_state=0)
    assert len(out) == 300


@pytest.mark.parametrize("total", [1, 2, 7, 1000])
def test_class_balance_int_augment_exact_total(imbalanced, total):
    out = class_balance(imbalanced, "label", augment=total, preserve=False, random_state=0)
    assert len(out) == total


def test_class_balance_nothing_to_add(imbalanced):
    out = class_balance(imbalanced, "label", augment={}, preserve=False)
    assert out.empty
    assert list(out.columns) == list(imbalanced.columns)
