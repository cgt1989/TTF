import numpy as np
import pandas as pd
import pytest

from ttf.adjustment.balance import balance_table
from ttf.adjustment.propensity import CovariateCoding
from ttf.adjustment.weighting import (
    compute_weights,
    effective_sample_size,
    truncate_weights,
)
from ttf.config import WeightingConfig


def test_weight_formulas():
    a = np.array([1, 1, 0, 0])
    e = np.array([0.8, 0.5, 0.5, 0.2])
    np.testing.assert_allclose(compute_weights(a, e, "iptw"), [1.25, 2, 2, 1.25])
    np.testing.assert_allclose(compute_weights(a, e, "stabilized_iptw"), [0.625, 1, 1, 0.625])
    np.testing.assert_allclose(compute_weights(a, e, "att"), [1, 1, 1, 0.25])
    np.testing.assert_allclose(compute_weights(a, e, "overlap"), [0.2, 0.5, 0.5, 0.2])
    with pytest.raises(NotImplementedError):
        compute_weights(a, e, "aipw")


def test_truncation_uses_type7_percentiles():
    w = np.arange(1, 101, dtype=float)
    r = truncate_weights(w, WeightingConfig(truncation="p5_95"))
    assert r.lower_bound == pytest.approx(5.95) and r.upper_bound == pytest.approx(95.05)
    assert r.n_truncated_lower == 5 and r.n_truncated_upper == 5
    assert truncate_weights(w, WeightingConfig(truncation="none")).n_truncated_upper == 0


def test_effective_sample_size():
    assert effective_sample_size(np.ones(10)) == pytest.approx(10)
    assert effective_sample_size(np.array([1, 1, 1, 9.0])) == pytest.approx(144 / 84)


def test_smd_binary_and_continuous():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "b": ["y", "y", "n", "y", "n", "n"]})
    a = np.array([1, 1, 1, 0, 0, 0])
    cods = [CovariateCoding("x", "continuous", columns=["x"], column_levels=[None], linear=True),
            CovariateCoding("b", "binary", levels=["n", "y"], reference="n", columns=["b[y]"], column_levels=["y"])]
    bal = balance_table(df, cods, a, None, "ATE")
    x = bal.set_index("label")
    # continuous: (2 - 5) / sqrt((1 + 1) / 2) = -3
    assert x.loc["x", "smd_unweighted"] == pytest.approx(-3.0)
    p1, p0 = 2 / 3, 1 / 3
    assert x.loc["b: y", "smd_unweighted"] == pytest.approx((p1 - p0) / np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2))
    # with weights that equalise the groups, the weighted SMD of b is zero
    w = np.array([1, 1, 2, 2, 1, 1.0])
    bal_w = balance_table(df, cods, a, w, "ATE").set_index("label")
    assert bal_w.loc["b: y", "smd_weighted"] == pytest.approx((0.5 - 0.5) / np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2))
