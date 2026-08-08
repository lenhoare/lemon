"""Dimensional algebra over the Planck-unit basis {L, T, E}.

Exponents are exact rationals (fractions.Fraction), because some quantities
have half-integer exponents in this basis — e.g. Gaussian-unit charge is
[q] = E^(1/2) L^(1/2). Quantities needing temperature or (SI) charge as an
independent dimension are NOT expressible here; see DECISIONS.md (D7).

Two jobs:

  pi_groups(dims)             Buckingham-pi: a basis of dimensionless power
                              products of the input variables, i.e. the
                              rational nullspace of the 3 x n dimension matrix.

  target_scaling(dims, dim_y) exponents alpha with prod(x_i^alpha_i) carrying
                              the target's dimension, so y / prod(x_i^alpha_i)
                              is dimensionless. Raises DimensionalInconsistency
                              if the target's dimension is not in the span of
                              the inputs' — for a genuine physical equation it
                              always is (Buckingham's theorem).

Because eml(x, y) = exp(x) - ln(y) only accepts and produces dimensionless
values, this module is where ALL dimensional pruning happens: the search
layer (gp.py) only ever sees dimensionless terminals.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from typing import Sequence

BASIS = ("L", "T", "E")


class DimensionalInconsistency(Exception):
    """The target's dimension cannot be formed from the input variables'."""


@dataclass(frozen=True)
class Dim:
    """Dimension as exponents over (Planck length, Planck time, Planck energy)."""

    L: Fraction = Fraction(0)
    T: Fraction = Fraction(0)
    E: Fraction = Fraction(0)

    @staticmethod
    def of(L=0, T=0, E=0) -> "Dim":
        return Dim(Fraction(L), Fraction(T), Fraction(E))

    def vector(self) -> tuple[Fraction, Fraction, Fraction]:
        return (self.L, self.T, self.E)

    @property
    def is_dimensionless(self) -> bool:
        return not any(self.vector())

    def __str__(self) -> str:
        if self.is_dimensionless:
            return "1"
        parts = [f"{b}^{e}" for b, e in zip(BASIS, self.vector()) if e != 0]
        return "·".join(parts)


DIMENSIONLESS = Dim.of()


def _rref(rows: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    """Reduced row echelon form over exact rationals. Returns (rref, pivot columns)."""
    rows = [list(r) for r in rows]
    m = len(rows)
    n = len(rows[0]) if rows else 0
    pivots: list[int] = []
    r = 0
    for col in range(n):
        pivot_row = next((i for i in range(r, m) if rows[i][col] != 0), None)
        if pivot_row is None:
            continue
        rows[r], rows[pivot_row] = rows[pivot_row], rows[r]
        pv = rows[r][col]
        rows[r] = [x / pv for x in rows[r]]
        for i in range(m):
            if i != r and rows[i][col] != 0:
                f = rows[i][col]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        pivots.append(col)
        r += 1
        if r == m:
            break
    return rows, pivots


def _nicify(v: list[Fraction]) -> tuple[Fraction, ...]:
    """Scale a rational vector to coprime integers with positive leading entry."""
    denoms = lcm(*(x.denominator for x in v)) if v else 1
    ints = [int(x * denoms) for x in v]
    g = 0
    for x in ints:
        g = gcd(g, abs(x))
    if g > 1:
        ints = [x // g for x in ints]
    lead = next((x for x in ints if x != 0), 1)
    if lead < 0:
        ints = [-x for x in ints]
    return tuple(Fraction(x) for x in ints)


def _dimension_matrix(dims: Sequence[Dim]) -> list[list[Fraction]]:
    """3 x n matrix; column j is variable j's exponent vector."""
    return [[d.vector()[k] for d in dims] for k in range(len(BASIS))]


def pi_groups(dims: Sequence[Dim]) -> list[tuple[Fraction, ...]]:
    """Basis of dimensionless power products (Buckingham-pi groups).

    Each returned tuple e gives a dimensionless terminal prod(x_i ^ e_i).
    A dimensionless input variable yields its own unit vector, so it
    survives as a terminal unchanged.
    """
    n = len(dims)
    if n == 0:
        return []
    rref, pivots = _rref(_dimension_matrix(dims))
    free = [j for j in range(n) if j not in pivots]
    basis = []
    for j in free:
        v = [Fraction(0)] * n
        v[j] = Fraction(1)
        for row_i, pc in enumerate(pivots):
            v[pc] = -rref[row_i][j]
        basis.append(_nicify(v))
    return basis


def target_scaling(dims: Sequence[Dim], target: Dim) -> tuple[Fraction, ...]:
    """Exponents alpha such that prod(x_i^alpha_i) has dimension `target`.

    Any particular solution works: two solutions differ by a pi-group, so the
    nondimensionalized target stays a function of the pi terminals either way.
    """
    n = len(dims)
    aug = _dimension_matrix(dims)
    tv = target.vector()
    for k in range(len(BASIS)):
        aug[k] = aug[k] + [tv[k]]
    rref, pivots = _rref(aug)
    if n in pivots:
        raise DimensionalInconsistency(
            f"target dimension {target} is not in the span of the input dimensions"
        )
    alpha = [Fraction(0)] * n
    for row_i, pc in enumerate(pivots):
        alpha[pc] = rref[row_i][n]
    return tuple(alpha)


def format_power_product(names: Sequence[str], exponents: Sequence[Fraction]) -> str:
    """Human-readable form of prod(names_i ^ exponents_i), e.g. 'theta/sigma'."""

    def factor(name: str, e: Fraction) -> str:
        if e == 1:
            return name
        if e.denominator == 1:
            return f"{name}^{e.numerator}"
        return f"{name}^({e})"

    num = [factor(nm, e) for nm, e in zip(names, exponents) if e > 0]
    den = [factor(nm, -e) for nm, e in zip(names, exponents) if e < 0]
    if not num and not den:
        return "1"
    top = "·".join(num) if num else "1"
    if not den:
        return top
    bottom = "·".join(den)
    if len(den) > 1:
        bottom = f"({bottom})"
    return f"{top}/{bottom}"
