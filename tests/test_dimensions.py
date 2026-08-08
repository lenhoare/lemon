from fractions import Fraction

import pytest

from paco.dimensions import (
    DIMENSIONLESS,
    Dim,
    DimensionalInconsistency,
    format_power_product,
    pi_groups,
    target_scaling,
)


def test_like_dimensioned_pair_gives_ratio():
    # theta, sigma both lengths -> one pi-group, theta/sigma
    groups = pi_groups([Dim.of(L=1), Dim.of(L=1)])
    assert groups == [(Fraction(1), Fraction(-1))]
    assert format_power_product(["theta", "sigma"], groups[0]) == "theta/sigma"


def test_dimensionless_variable_is_its_own_pi_group():
    groups = pi_groups([DIMENSIONLESS, Dim.of(L=-1, E=1)])
    assert groups == [(Fraction(1), Fraction(0))]


def test_full_rank_inputs_have_no_pi_groups():
    # omega = 1/T, c = L/T: dimension matrix has rank 2 with 2 variables
    assert pi_groups([Dim.of(T=-1), Dim.of(L=1, T=-1)]) == []


def test_target_scaling_wavenumber():
    # k = omega/c: y* = k / (omega^1 c^-1) = k*c/omega
    alpha = target_scaling([Dim.of(T=-1), Dim.of(L=1, T=-1)], Dim.of(L=-1))
    assert alpha == (Fraction(1), Fraction(-1))


def test_target_scaling_inconsistent_raises():
    with pytest.raises(DimensionalInconsistency):
        target_scaling([Dim.of(L=1)], Dim.of(E=1))


def test_fractional_exponents_gaussian_charge():
    # [q] = E^(1/2) L^(1/2); q^2 / (E * L) is dimensionless
    q = Dim.of(L=Fraction(1, 2), E=Fraction(1, 2))
    groups = pi_groups([q, Dim.of(E=1), Dim.of(L=1)])
    assert len(groups) == 1
    # nicified to integer exponents: q^2 * E^-1 * L^-1
    assert groups[0] == (Fraction(2), Fraction(-1), Fraction(-1))
