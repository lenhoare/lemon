"""Real FSReD data via the PMLB mirror (decision D8 upgrade).

The Feynman Symbolic Regression Database is mirrored per-equation in PMLB
(github.com/EpistasisLab/pmlb) as gzipped TSVs with named columns and the
dependent variable in a 'target' column — far lighter than MIT's monolithic
tarball, and loadable with the stdlib. Files are cached in a local data
directory (default ./data) after first download.

Naming: PMLB mostly uses feynman_<key with dots as underscores>, but renamed
a few equations (e.g. paper key I.6.20 is PMLB feynman_I_6_2); Problem.pmlb
overrides the derived name where they disagree.

Column order in the files is arbitrary, so variables are mapped by NAME
against Problem.variables — never by position. Every load is verified
against the problem's ground-truth formula; a mismatch means a mis-mapped
column or a mis-entered formula and is a hard error, same philosophy as
the DimensionalInconsistency check.
"""

from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

from .feynman import Problem

PMLB_URL = "https://github.com/EpistasisLab/pmlb/raw/master/datasets/{name}/{name}.tsv.gz"
VERIFY_RTOL = 1e-8


class DatasetUnavailable(Exception):
    """No real dataset exists (or could be fetched/understood) for this problem."""


def pmlb_name(problem: Problem) -> str:
    if problem.pmlb:
        return problem.pmlb
    if problem.key.startswith("toy."):
        raise DatasetUnavailable(f"{problem.key} is synthetic-only; no real dataset")
    return "feynman_" + problem.key.replace(".", "_")


def _download(name: str, data_dir: Path) -> Path:
    path = data_dir / f"{name}.tsv.gz"
    if path.exists():
        return path
    data_dir.mkdir(parents=True, exist_ok=True)
    url = PMLB_URL.format(name=name)
    req = urllib.request.Request(url, headers={"User-Agent": "paco/0.1"})
    with urllib.request.urlopen(req) as resp:
        blob = resp.read()
    if blob[:2] != b"\x1f\x8b":
        # GitHub serves an HTML error page for unknown dataset names
        raise DatasetUnavailable(f"{url} did not return a gzip file — wrong PMLB name?")
    path.write_bytes(blob)
    return path


def _read_tsv_gz(path: Path) -> tuple[list[str], np.ndarray]:
    with gzip.open(path, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
        data = np.loadtxt(f, delimiter="\t", ndmin=2)
    return header, data


def load_real(
    problem: Problem,
    data_dir: str | Path = "data",
    n: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(X, y) from the real dataset, columns ordered like problem.variables.

    Subsamples to n rows without replacement when n is smaller than the file.
    Verifies y against the ground-truth formula and that all variable columns
    are strictly positive (nondimensionalize takes rational powers of them).
    """
    name = pmlb_name(problem)
    header, data = _read_tsv_gz(_download(name, Path(data_dir)))

    try:
        var_idx = [header.index(v.name) for v in problem.variables]
        target_idx = header.index("target")
    except ValueError as e:
        raise DatasetUnavailable(
            f"{name}: column mismatch — file has {header}, "
            f"problem wants {[v.name for v in problem.variables]} + 'target'"
        ) from e

    if n is not None and n < data.shape[0]:
        rng = rng or np.random.default_rng(0)
        data = data[rng.choice(data.shape[0], size=n, replace=False)]

    X = data[:, var_idx]
    y = data[:, target_idx]

    if np.any(X <= 0):
        raise DatasetUnavailable(
            f"{name}: non-positive values in variable columns; "
            "pi-group construction needs strictly positive data (see feynman.py)"
        )
    cols = {v.name: X[:, j] for j, v in enumerate(problem.variables)}
    expected = problem.func(cols)
    rel = np.max(np.abs(expected - y) / np.maximum(np.abs(y), 1e-300))
    if rel > VERIFY_RTOL:
        raise DatasetUnavailable(
            f"{name}: data disagrees with ground-truth formula "
            f"(max rel err {rel:.2e}) — mis-mapped column or wrong formula entry"
        )
    return X, y
