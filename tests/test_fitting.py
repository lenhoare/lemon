import numpy as np

from paco.fitting import fit_constants, nrmse
from paco.tree import Const, Eml, One, PiVar


def test_nrmse_constant_target_uses_mean_scale():
    y = np.ones(100)
    assert nrmse(np.ones(100), y) < 1e-12
    assert nrmse(np.full(100, 2.0), y) == 1.0


def test_nonfinite_prediction_scores_inf():
    y = np.ones(3)
    assert nrmse(np.array([1.0, np.nan, 1.0]), y) == float("inf")


def test_recover_log_constant():
    # y = 5 - ln(x) is exactly eml(c, x) with c = ln 5
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 5.0, 500)
    y = 5.0 - np.log(x)
    tree = Eml(Const(), PiVar(0))
    consts, err = fit_constants(tree, x[:, None], y, rng)
    assert err < 1e-8
    assert np.isclose(np.exp(consts[0]), 5.0, rtol=1e-4)


def test_constant_free_tree_needs_no_fit():
    y = np.full(50, np.e)
    consts, err = fit_constants(Eml(One(), One()), np.empty((50, 0)), y, np.random.default_rng(0))
    assert consts.size == 0
    assert err < 1e-12
