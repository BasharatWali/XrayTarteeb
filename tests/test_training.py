import numpy as np

from xraytarteeb.training.train_tb_head import balanced_weights


def test_balanced_weights_equalise_dataset_and_class_cells():
    y = np.array([1] * 800 + [0] * 7600 + [1] * 58 + [0] * 80)
    g = np.array([0] * 8400 + [1] * 138)
    w = balanced_weights(y, g)
    totals = [w[(g == k) & (y == c)].sum() for k in (0, 1) for c in (0, 1)]
    assert np.allclose(totals, totals[0])
    assert np.isclose(w.sum(), len(y))


def test_nonnegative_head_has_no_negative_weights():
    from xraytarteeb.metrics import roc_auc
    from xraytarteeb.training.train_tb_head import _NonNegLogistic

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    Z = rng.normal(size=(300, 6)) + np.outer(y, [1.5, 0.8, 0, 0, -1.0, 0])  # one truly negative feature
    m = _NonNegLogistic().fit(Z, y)
    assert (m.coef_ >= 0).all() and m.coef_[0, 0] > 0
    assert m.coef_[0, 4] == 0  # the negative signal is not allowed to lower the score
    assert roc_auc(y, m.predict_proba(Z)[:, 1]) > 0.8
