"""Probe: how well can small eml trees express multiplicative structure?

THE core scientific risk of PACO (DECISIONS.md D6): Feynman equations are
dominated by products and powers, but eml is exp/ln-additive — x*y, x/y and
x^2 are only reachable through nested towers with near-degenerate constants.
This probe random-searches trees up to a given depth against a few canonical
targets and reports the best NRMSE found, i.e. a cheap empirical answer to
"is the eml basis findable-in-practice for multiplicative physics?"

Run BEFORE investing in big GP sweeps:

    .venv/bin/python experiments/probe_expressiveness.py --trees 1500 --depth 5

Interpretation: NRMSE ~ 1e-2 or worse on x*y at depth 5 means the v1 GP will
not recover product laws exactly, and v2 should consider adding a ratio/product
operator or seeding known eml-idioms (e.g. the 1/y motif eml(eml(c, y), 1)).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paco.fitting import fit_constants  # noqa: E402
from paco.tree import random_tree, size, to_math, to_str  # noqa: E402

TARGETS = {
    "x*y": lambda x, y: x * y,
    "x/y": lambda x, y: x / y,
    "x^2": lambda x, y: x**2,
    "exp(-x^2/2)": lambda x, y: np.exp(-(x**2) / 2.0),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", type=int, default=1500, help="random trees per target")
    parser.add_argument("--depth", type=int, default=5, help="max tree depth")
    parser.add_argument("--n", type=int, default=300, help="sample points")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ops", default="eml",
        help="comma-separated operator set (default pure eml — the D6 question)",
    )
    args = parser.parse_args()
    ops = tuple(args.ops.split(","))

    rng = np.random.default_rng(args.seed)
    x = rng.uniform(1.0, 2.0, args.n)
    y = rng.uniform(1.0, 2.0, args.n)
    X = np.column_stack([x, y])

    print(f"{'target':>14s}  {'best NRMSE':>11s}  {'size':>4s}  best tree")
    for name, f in TARGETS.items():
        target = f(x, y)
        best_err, best_tree, best_consts = float("inf"), None, None
        for _ in range(args.trees):
            tree = random_tree(rng, n_terminals=2, max_depth=args.depth, ops=ops)
            consts, err = fit_constants(tree, X, target, rng, restarts=2)
            if err < best_err:
                best_err, best_tree, best_consts = err, tree, consts
        print(
            f"{name:>14s}  {best_err:11.3e}  {size(best_tree):4d}  "
            f"{to_str(best_tree, ['x', 'y'])}"
        )
        print(f"{'':>14s}  as math: {to_math(best_tree, best_consts, ['x', 'y'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
