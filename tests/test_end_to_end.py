"""End-to-end: problem -> reduction -> GP, small budgets, fixed seeds."""

import numpy as np

from paco.feynman import PROBLEMS, generate, nondimensionalize
from paco.gp import GPConfig, run_gp


def _solve(key, **overrides):
    problem = PROBLEMS[key]
    rng = np.random.default_rng(0)
    X, y = generate(problem, 400, rng)
    X_pi, y_star, red = nondimensionalize(problem, X, y)
    params = dict(pop_size=60, generations=12, fit_restarts=2, seed=1)
    params.update(overrides)
    config = GPConfig(**params)
    best = run_gp(X_pi, y_star, config=config, verbose=False)
    return best, red


def test_wavenumber_solved_by_dimensional_analysis_alone():
    # I.29.4: no pi-groups; y* is identically 1, found before/at generation 0
    best, red = _solve("I.29.4", pop_size=20, generations=3)
    assert red.terminal_names == ()
    assert red.target_expr == "k·c/omega"
    assert best.nrmse < 1e-9


def test_friction_reduces_to_single_terminal():
    # I.12.1: y* = mu exactly
    best, red = _solve("I.12.1", pop_size=30, generations=5)
    assert red.terminal_names == ("mu",)
    assert best.nrmse < 1e-9


def test_gp_recovers_log_law():
    # toy.log: y = 5 - ln x = eml(ln 5, x)
    best, _ = _solve("toy.log")
    assert best.nrmse < 1e-3
