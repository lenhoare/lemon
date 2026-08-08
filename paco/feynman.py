"""Benchmark problems: typed variables, synthetic data, nondimensionalization.

v1 ships a small hand-entered registry (two warm-up toys + three Feynman
equations) with data synthesized from the ground-truth formula over uniform
ranges, mirroring how the Feynman Symbolic Regression Database (FSReD) was
generated. Ranges approximate the FSReD ones. Swapping in the real downloaded
dataset is a v1.1 task: add a loader that reads the FSReD table for a key and
returns the same (X, y) contract as generate().

The nondimensionalize() step is decision D1 in action: it converts a raw
dimensioned problem into
    * dimensionless terminals  (pi-groups of the input variables), and
    * a dimensionless target   y* = y / prod(x_i^alpha_i),
so the search layer only ever sees dimensionless data.

All variable ranges must be strictly positive: pi-groups take rational powers
of the columns, and eml's ln-side needs positive inputs anyway.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Sequence

import numpy as np

from .dimensions import (
    DIMENSIONLESS,
    Dim,
    format_power_product,
    pi_groups,
    target_scaling,
)


@dataclass(frozen=True)
class Variable:
    name: str
    dim: Dim
    low: float
    high: float


@dataclass(frozen=True)
class Problem:
    key: str
    formula: str
    variables: tuple[Variable, ...]
    target_name: str
    target_dim: Dim
    func: Callable[[dict[str, np.ndarray]], np.ndarray]
    note: str = ""
    pmlb: str = ""  # PMLB dataset name when it differs from the derived one


@dataclass(frozen=True)
class Reduction:
    """Record of how a problem was nondimensionalized (for reporting)."""

    terminal_names: tuple[str, ...]
    terminal_exponents: tuple[tuple[Fraction, ...], ...]
    target_exponents: tuple[Fraction, ...]
    target_expr: str  # e.g. "k·c/omega"


def generate(
    problem: Problem, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Sample raw (X, y): columns uniform over each variable's range."""
    cols = {
        v.name: rng.uniform(v.low, v.high, size=n) for v in problem.variables
    }
    X = np.column_stack([cols[v.name] for v in problem.variables])
    y = problem.func(cols)
    return X, y


def _power_product(X: np.ndarray, exponents: Sequence[Fraction]) -> np.ndarray:
    out = np.ones(X.shape[0])
    for j, e in enumerate(exponents):
        if e != 0:
            out = out * X[:, j] ** float(e)
    return out


def nondimensionalize(
    problem: Problem, X: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, Reduction]:
    """Return (X_pi, y_star, reduction).

    X_pi: (n, k) matrix of pi-group terminal values (k may be 0).
    y_star: dimensionless target y / prod(x_i^alpha_i).
    """
    dims = [v.dim for v in problem.variables]
    names = [v.name for v in problem.variables]

    groups = pi_groups(dims)
    alpha = target_scaling(dims, problem.target_dim)

    if groups:
        X_pi = np.column_stack([_power_product(X, g) for g in groups])
    else:
        X_pi = np.empty((X.shape[0], 0))
    y_star = y / _power_product(X, alpha)

    terminal_names = tuple(format_power_product(names, g) for g in groups)
    if any(a != 0 for a in alpha):
        neg = tuple(-a for a in alpha)
        target_expr = format_power_product(
            [problem.target_name] + names, (Fraction(1),) + neg
        )
    else:
        target_expr = problem.target_name
    return X_pi, y_star, Reduction(terminal_names, tuple(groups), tuple(alpha), target_expr)


# ---------------------------------------------------------------------------
# dimension vocabulary (D7): everything is derived from the {L, T, E} basis.
# Temperature and charge are NOT new base dimensions:
#   - kB = 1 (natural units), so temperature IS energy: [T] = E.
#   - Gaussian/Heaviside-Lorentz units, so from F = q^2/r^2:
#     [q] = (energy * length)^(1/2) — half-integer exponents, hence Fraction.
# Constants like kb and epsilon appearing as FSReD data columns are pure
# numbers (dimensionless variables), never fitted c_i constants.

LENGTH = Dim.of(L=1)
TIME = Dim.of(T=1)
ENERGY = Dim.of(E=1)
FORCE = Dim.of(L=-1, E=1)          # energy / length
MASS = Dim.of(L=-2, T=2, E=1)      # from E = m c^2
VELOCITY = Dim.of(L=1, T=-1)
FREQUENCY = Dim.of(T=-1)
VOLUME = Dim.of(L=3)
PRESSURE = Dim.of(L=-3, E=1)
TEMPERATURE = ENERGY               # kB = 1
CHARGE = Dim.of(L=Fraction(1, 2), E=Fraction(1, 2))  # Gaussian units

# Natural-units conventions for common FSReD symbol names — an authoring
# aid for adding PROBLEMS entries (problems still declare dims explicitly;
# check against the actual equation, names like 'T' are overloaded in FSReD).
KNOWN_DIMS = {
    "q": CHARGE, "q1": CHARGE, "q2": CHARGE,
    "T": TEMPERATURE,
    "kb": DIMENSIONLESS,       # Boltzmann constant: pure number, kB = 1
    "epsilon": DIMENSIONLESS,  # vacuum permittivity: pure number, Gaussian units
    "c": VELOCITY,
    "hbar": Dim.of(T=1, E=1), "h": Dim.of(T=1, E=1),
    "m": MASS, "m1": MASS, "m2": MASS,
    "r": LENGTH, "x": LENGTH, "y": LENGTH, "z": LENGTH, "d": LENGTH,
    "t": TIME,
    "omega": FREQUENCY, "omega_0": FREQUENCY,
    "v": VELOCITY, "u": VELOCITY,
    "g": Dim.of(L=1, T=-2),    # acceleration
}


# ---------------------------------------------------------------------------
# registry

_FORCE = FORCE

PROBLEMS: dict[str, Problem] = {
    "toy.log": Problem(
        key="toy.log",
        formula="y = 5 - ln(x)",
        variables=(Variable("x", DIMENSIONLESS, 0.5, 5.0),),
        target_name="y",
        target_dim=DIMENSIONLESS,
        func=lambda v: 5.0 - np.log(v["x"]),
        note="Warm-up: exactly eml(c, x) with c = ln 5. The GP should nail this fast.",
    ),
    "toy.exp": Problem(
        key="toy.exp",
        formula="y = exp(-x)",
        variables=(Variable("x", DIMENSIONLESS, 0.0, 3.0),),
        target_name="y",
        target_dim=DIMENSIONLESS,
        func=lambda v: np.exp(-v["x"]),
        note=(
            "Needs eml(eml(c, eml(x, 1)), 1) with c near the -30 bound so that "
            "exp(c) ~ 0 — a first taste of how eml reaches ordinary forms only "
            "through degenerate constants (see DECISIONS.md D6)."
        ),
    ),
    "toy.prod": Problem(
        key="toy.prod",
        formula="y = x1 * x2",
        variables=(
            Variable("x1", DIMENSIONLESS, 1.0, 2.0),
            Variable("x2", DIMENSIONLESS, 1.0, 2.0),
        ),
        target_name="y",
        target_dim=DIMENSIONLESS,
        func=lambda v: v["x1"] * v["x2"],
        note=(
            "The D6 stress case: near-unsolvable in pure eml (probe NRMSE ~0.35), "
            "a single mul node with the v2 operator set."
        ),
    ),
    "I.12.1": Problem(
        key="I.12.1",
        formula="F = mu * Nn",
        variables=(
            Variable("mu", DIMENSIONLESS, 1.0, 5.0),
            Variable("Nn", _FORCE, 1.0, 5.0),
        ),
        target_name="F",
        target_dim=_FORCE,
        func=lambda v: v["mu"] * v["Nn"],
        note="Dimensional reduction turns this into y* = mu: a single-terminal tree.",
    ),
    "I.29.4": Problem(
        key="I.29.4",
        formula="k = omega / c",
        variables=(
            Variable("omega", Dim.of(T=-1), 1.0, 10.0),
            Variable("c", Dim.of(L=1, T=-1), 1.0, 10.0),
        ),
        target_name="k",
        target_dim=Dim.of(L=-1),
        func=lambda v: v["omega"] / v["c"],
        note=(
            "No pi-groups exist, and y* = k·c/omega is identically 1 — "
            "dimensional analysis alone solves it before any search happens."
        ),
    ),
    "I.12.2": Problem(
        key="I.12.2",
        formula="F = q1*q2 / (4*pi*epsilon*r^2)",
        variables=(
            Variable("q1", CHARGE, 1.0, 5.0),
            Variable("q2", CHARGE, 1.0, 5.0),
            Variable("epsilon", DIMENSIONLESS, 1.0, 5.0),
            Variable("r", LENGTH, 1.0, 5.0),
        ),
        target_name="F",
        target_dim=FORCE,
        func=lambda v: v["q1"] * v["q2"] / (4 * np.pi * v["epsilon"] * v["r"] ** 2),
        note=(
            "Charge as a derived type (D7): [q] = (E·L)^1/2, epsilon a pure "
            "number. Reduces to y* = F·r²/q1² = (q2/q1)/(4π·epsilon)."
        ),
    ),
    "I.39.22": Problem(
        key="I.39.22",
        formula="P = n*kb*T/V   (ideal gas)",
        variables=(
            Variable("n", DIMENSIONLESS, 1.0, 5.0),
            Variable("T", TEMPERATURE, 1.0, 5.0),
            Variable("V", VOLUME, 1.0, 5.0),
            Variable("kb", DIMENSIONLESS, 1.0, 5.0),
        ),
        target_name="P",
        target_dim=PRESSURE,
        func=lambda v: v["n"] * v["kb"] * v["T"] / v["V"],
        note=(
            "Temperature as energy (D7, kB = 1): T carries dim E, kb is a "
            "dimensionless data column. Reduces to y* = P·V/T = n·kb."
        ),
    ),
    "I.6.20": Problem(
        key="I.6.20",
        formula="f = exp(-(theta/sigma)^2 / 2) / (sqrt(2*pi) * sigma)",
        variables=(
            Variable("theta", Dim.of(L=1), 1.0, 3.0),
            Variable("sigma", Dim.of(L=1), 1.0, 3.0),
        ),
        target_name="f",
        target_dim=Dim.of(L=-1),
        func=lambda v: np.exp(-((v["theta"] / v["sigma"]) ** 2) / 2.0)
        / (np.sqrt(2.0 * np.pi) * v["sigma"]),
        note=(
            "Stretch target: after reduction, y* = g(theta/sigma) with a squared "
            "argument, and squaring is expensive to express in pure eml "
            "(see DECISIONS.md D6). Expect approximate fits in v1."
        ),
        pmlb="feynman_I_6_2",  # PMLB renamed the paper's I.6.20 Gaussian trio
    ),
}
