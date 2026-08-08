"""Numeric layer: fit the free dimensionless constants of a tree to data.

Kept deliberately ignorant of the search layer (gp.py imports this, never the
reverse). Constants live inside exp/ln towers, so the least-squares landscape
is multimodal and can be brutally ill-conditioned — hence multiple random
restarts (decision D5). Bounds of |c| <= 30 cover the useful range: e^30 is
already ~1e13, and c -> -30 makes exp(c) ~ 1e-13, which is how eml trees
"switch off" the exp term to reach pure -ln behaviour.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .tree import Node, count_consts, evaluate

BIG_RESIDUAL = 1e6
CONST_BOUND = 30.0


def nrmse(pred: np.ndarray, y: np.ndarray) -> float:
    """RMSE normalized by std(y); falls back to |mean| scale for constant targets."""
    if not np.all(np.isfinite(pred)):
        return float("inf")
    scale = float(np.std(y))
    if scale <= 1e-12 * max(1.0, abs(float(np.mean(y)))):
        scale = max(1.0, float(np.mean(np.abs(y))))
    with np.errstate(over="ignore"):
        return float(np.sqrt(np.mean((pred - y) ** 2)) / scale)


def fit_constants(
    tree: Node,
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    restarts: int = 3,
    max_nfev: int = 200,
) -> tuple[np.ndarray, float]:
    """Fit the tree's Const leaves (preorder order) by bounded least squares.

    Returns (best constants, NRMSE at those constants). NaN predictions are
    mapped to a large finite residual during optimization so the optimizer can
    climb out of invalid regions, but the returned NRMSE is computed on the
    raw prediction — an individual that still hits invalid domains scores inf.
    """
    k = count_consts(tree)
    if k == 0:
        empty = np.empty(0)
        return empty, nrmse(evaluate(tree, X, empty), y)

    def residuals(c: np.ndarray) -> np.ndarray:
        r = evaluate(tree, X, c) - y
        return np.where(np.isfinite(r), np.clip(r, -BIG_RESIDUAL, BIG_RESIDUAL), BIG_RESIDUAL)

    best_c: np.ndarray | None = None
    best_err = float("inf")
    for i in range(max(1, restarts)):
        c0 = np.zeros(k) if i == 0 else rng.normal(0.0, 3.0, size=k)
        c0 = np.clip(c0, -CONST_BOUND + 1e-9, CONST_BOUND - 1e-9)
        try:
            res = least_squares(
                residuals, c0, bounds=(-CONST_BOUND, CONST_BOUND), max_nfev=max_nfev
            )
        except Exception:
            continue
        err = nrmse(evaluate(tree, X, res.x), y)
        if err < best_err:
            best_c, best_err = res.x, err
    if best_c is None:
        best_c = np.zeros(k)
        best_err = nrmse(evaluate(tree, X, best_c), y)
    return best_c, best_err
