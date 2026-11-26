import numpy as np
import pytest

from xraytarteeb.metrics import roc_auc, sens_spec, threshold_for_sensitivity, threshold_for_specificity


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = rng.normal(size=400) + y * 1.2
    s[::7] = np.round(s[::7], 1)  # add ties
    return y, s


def test_auc_matches_sklearn(data):
    sk = pytest.importorskip("sklearn.metrics")
    y, s = data
    assert roc_auc(y, s) == pytest.approx(sk.roc_auc_score(y, s), abs=1e-9)


@pytest.mark.parametrize("target", [0.8, 0.9, 0.95])
def test_threshold_for_sensitivity(data, target):
    y, s = data
    t = threshold_for_sensitivity(y, s, target)
    assert sens_spec(y, s, t)[0] >= target
    # the next higher positive score would drop below target
    higher = np.sort(s[y == 1])
    higher = higher[higher > t]
    if len(higher):
        assert sens_spec(y, s, higher[0])[0] < target


@pytest.mark.parametrize("target", [0.9, 0.95])
def test_threshold_for_specificity(data, target):
    y, s = data
    t = threshold_for_specificity(y, s, target)
    assert sens_spec(y, s, t)[1] >= target
