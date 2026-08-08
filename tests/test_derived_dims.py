"""D7: temperature and charge as derived types over {L, T, E}."""

from fractions import Fraction

import numpy as np

from paco.feynman import (
    CHARGE,
    ENERGY,
    PROBLEMS,
    TEMPERATURE,
    generate,
    nondimensionalize,
)
from paco.gp import GPConfig, run_gp


def test_temperature_is_energy():
    assert TEMPERATURE == ENERGY


def test_charge_is_half_integer():
    assert CHARGE.L == Fraction(1, 2) and CHARGE.E == Fraction(1, 2)


def _reduce(key, n=400):
    problem = PROBLEMS[key]
    rng = np.random.default_rng(0)
    X, y = generate(problem, n, rng)
    return problem, nondimensionalize(problem, X, y)


def test_coulomb_reduction():
    # y* = F*r^2/q1^2, terminals q1/q2 and epsilon
    _, (X_pi, y_star, red) = _reduce("I.12.2")
    assert red.terminal_names == ("q1/q2", "epsilon")
    assert red.target_expr == "F·r^2/q1^2"
    # ground truth in reduced coordinates: y* = (q2/q1) / (4 pi epsilon)
    expected = 1.0 / (4 * np.pi * X_pi[:, 1] * X_pi[:, 0])
    assert np.allclose(y_star, expected)


def test_ideal_gas_reduction():
    # y* = P*V/T, terminals n and kb — ground truth y* = n*kb
    _, (X_pi, y_star, red) = _reduce("I.39.22")
    assert set(red.terminal_names) == {"n", "kb"}
    assert np.allclose(y_star, X_pi[:, 0] * X_pi[:, 1])


def test_gp_solves_ideal_gas():
    _, (X_pi, y_star, _) = _reduce("I.39.22")
    config = GPConfig(pop_size=40, generations=5, fit_restarts=2, seed=1)
    best = run_gp(X_pi, y_star, config=config, verbose=False)
    assert best.nrmse < 1e-9


def test_gp_solves_coulomb():
    _, (X_pi, y_star, _) = _reduce("I.12.2")
    config = GPConfig(pop_size=80, generations=15, fit_restarts=2, seed=1)
    best = run_gp(X_pi, y_star, config=config, verbose=False)
    assert best.nrmse < 1e-6
