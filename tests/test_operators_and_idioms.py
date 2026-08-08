"""v2 additions: mul/div operators (D9) and idiom seeding (D10)."""

import numpy as np

from paco.feynman import PROBLEMS, generate, nondimensionalize
from paco.fitting import fit_constants
from paco.gp import GPConfig, run_gp
from paco.idioms import idiom_trees
from paco.tree import (
    Const,
    Div,
    Eml,
    Mul,
    One,
    PiVar,
    evaluate,
    nodes,
    random_tree,
    to_str,
)


def test_mul_div_evaluation():
    X = np.array([[2.0, 3.0], [4.0, 5.0]])
    assert np.allclose(evaluate(Mul(PiVar(0), PiVar(1)), X, np.empty(0)), [6.0, 20.0])
    assert np.allclose(evaluate(Div(PiVar(0), PiVar(1)), X, np.empty(0)), [2 / 3, 4 / 5])


def test_div_by_zero_is_nonfinite_not_crash():
    out = evaluate(Div(One(), Const()), np.empty((3, 0)), np.array([0.0]))
    assert not np.any(np.isfinite(out))


def test_pure_eml_ops_restriction():
    rng = np.random.default_rng(0)
    for _ in range(100):
        t = random_tree(rng, n_terminals=2, max_depth=4, ops=("eml",))
        assert not any(isinstance(n, (Mul, Div)) for n in nodes(t))


def test_idioms_respect_operator_set():
    pure = idiom_trees(2, ("eml",))
    full = idiom_trees(2, ("eml", "mul", "div"))
    assert pure and full
    assert not any(isinstance(n, (Mul, Div)) for t in pure for n in nodes(t))
    assert any(isinstance(n, Mul) for t in full for n in nodes(t))
    assert any(to_str(t) == "div(x0, x1)" for t in full)


def test_gaussian_idiom_fits_i620_exactly():
    # y* = f*theta = pi * exp(-pi^2/2) / sqrt(2 pi), pi = theta/sigma:
    # exactly the x-weighted Gaussian idiom c1*x * exp(c2*x^2)
    problem = PROBLEMS["I.6.20"]
    rng = np.random.default_rng(0)
    X, y = generate(problem, 400, rng)
    X_pi, y_star, _ = nondimensionalize(problem, X, y)
    x = PiVar(0)
    tree = Mul(Mul(Const(), x), Eml(Mul(Const(), Mul(x, x)), One()))
    consts, err = fit_constants(tree, X_pi, y_star, rng)
    assert err < 1e-8
    assert np.isclose(consts[0], 1 / np.sqrt(2 * np.pi), rtol=1e-3)
    assert np.isclose(consts[1], -0.5, rtol=1e-3)


def test_gp_solves_product_with_mul():
    # toy.prod was the D6 stress case; with mul it's a depth-1 tree
    problem = PROBLEMS["toy.prod"]
    rng = np.random.default_rng(0)
    X, y = generate(problem, 300, rng)
    X_pi, y_star, _ = nondimensionalize(problem, X, y)
    config = GPConfig(pop_size=40, generations=5, fit_restarts=2, seed=1)
    best = run_gp(X_pi, y_star, config=config, verbose=False)
    assert best.nrmse < 1e-9
