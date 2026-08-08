"""Loader tests run offline: files are planted in the cache dir so no
download happens; the network path is exercised manually via
`python -m paco.run --real`."""

import gzip

import numpy as np
import pytest

from paco.dataset import DatasetUnavailable, load_real, pmlb_name
from paco.feynman import PROBLEMS


def _plant(tmp_path, name, header, rows):
    lines = ["\t".join(header)] + ["\t".join(f"{v!r}" for v in r) for r in rows]
    (tmp_path / f"{name}.tsv.gz").write_bytes(gzip.compress("\n".join(lines).encode()))


def test_pmlb_names():
    assert pmlb_name(PROBLEMS["I.12.1"]) == "feynman_I_12_1"
    assert pmlb_name(PROBLEMS["I.29.4"]) == "feynman_I_29_4"
    # PMLB renamed the paper's I.6.20 -> feynman_I_6_2 (override field)
    assert pmlb_name(PROBLEMS["I.6.20"]) == "feynman_I_6_2"
    with pytest.raises(DatasetUnavailable):
        pmlb_name(PROBLEMS["toy.log"])


def test_columns_mapped_by_name_not_position(tmp_path):
    # scrambled column order relative to problem.variables (mu, Nn)
    rows = [(3.0, 2.0, 6.0), (5.0, 4.0, 20.0)]  # Nn, mu, target with F = mu*Nn
    _plant(tmp_path, "feynman_I_12_1", ["Nn", "mu", "target"], rows)
    X, y = load_real(PROBLEMS["I.12.1"], tmp_path)
    assert np.allclose(X, [[2.0, 3.0], [4.0, 5.0]])  # reordered to (mu, Nn)
    assert np.allclose(y, [6.0, 20.0])


def test_formula_mismatch_is_hard_error(tmp_path):
    _plant(tmp_path, "feynman_I_12_1", ["Nn", "mu", "target"], [(3.0, 2.0, 7.0)])
    with pytest.raises(DatasetUnavailable, match="disagrees"):
        load_real(PROBLEMS["I.12.1"], tmp_path)


def test_missing_column_is_hard_error(tmp_path):
    _plant(tmp_path, "feynman_I_12_1", ["Nn", "wrong", "target"], [(3.0, 2.0, 6.0)])
    with pytest.raises(DatasetUnavailable, match="column mismatch"):
        load_real(PROBLEMS["I.12.1"], tmp_path)


def test_subsampling(tmp_path):
    rows = [(float(i), 2.0, 2.0 * i) for i in range(1, 51)]  # Nn=i, mu=2
    _plant(tmp_path, "feynman_I_12_1", ["Nn", "mu", "target"], rows)
    X, y = load_real(PROBLEMS["I.12.1"], tmp_path, n=10, rng=np.random.default_rng(0))
    assert X.shape == (10, 2) and y.shape == (10,)
    assert np.allclose(y, X[:, 0] * X[:, 1])
