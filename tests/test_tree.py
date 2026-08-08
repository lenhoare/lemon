import numpy as np

from paco.tree import (
    Const,
    Eml,
    One,
    PiVar,
    count_consts,
    depth,
    evaluate,
    nodes,
    random_tree,
    replace,
    size,
    to_str,
)


def test_eml_of_ones():
    # eml(1, 1) = exp(1) - ln(1) = e
    X = np.empty((4, 0))
    out = evaluate(Eml(One(), One()), X, np.empty(0))
    assert np.allclose(out, np.e)


def test_ln_of_nonpositive_is_nan_not_crash():
    # eml(1, c) with c = -1: ln(-1) is invalid -> NaN, no exception
    out = evaluate(Eml(One(), Const()), np.empty((3, 0)), np.array([-1.0]))
    assert np.all(np.isnan(out))


def test_consts_assigned_in_preorder():
    # eml(c0, c1): first const feeds exp, second feeds ln
    tree = Eml(Const(), Const())
    out = evaluate(tree, np.empty((2, 0)), np.array([0.0, np.e]))
    assert np.allclose(out, 1.0 - 1.0)


def test_structure_utilities():
    tree = Eml(Eml(Const(), PiVar(0)), One())
    assert size(tree) == 5
    assert depth(tree) == 2
    assert count_consts(tree) == 1
    assert to_str(tree, ["x"]) == "eml(eml(c, x), 1)"
    assert len(nodes(tree)) == 5


def test_replace_by_preorder_index():
    tree = Eml(Eml(Const(), PiVar(0)), One())
    # preorder: 0=root, 1=eml(c,x), 2=c, 3=x, 4=1
    assert to_str(replace(tree, 3, One())) == "eml(eml(c, 1), 1)"
    assert to_str(replace(tree, 4, PiVar(0))) == "eml(eml(c, x0), x0)"
    assert to_str(replace(tree, 0, One())) == "1"
    # original untouched (trees are immutable)
    assert to_str(tree) == "eml(eml(c, x0), 1)"


def test_random_tree_respects_depth():
    rng = np.random.default_rng(0)
    for _ in range(200):
        t = random_tree(rng, n_terminals=2, max_depth=4)
        assert depth(t) <= 4
