# PACO

Symbolic regression over trees built from a single binary operator,
`eml(x, y) = exp(x) − ln(y)`, with dimensional consistency enforced *by
construction*: input variables enter the search only as dimensionless
Buckingham-π groups, so every representable tree is dimensionally valid.

Spec: `project_spec.md`. Design calls and their reasons: `DECISIONS.md`
(read it before changing anything structural — the spec's open question is
resolved there as D1).

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

.venv/bin/pytest                     # 30 tests, ~2 s
.venv/bin/python -m paco.run --list
.venv/bin/python -m paco.run --problem toy.log
.venv/bin/python -m paco.run --problem I.12.1
.venv/bin/python -m paco.run --problem I.6.20 --real   # real FSReD data (auto-downloads)
```

## How a run works

```
Problem (feynman.py)        variables with {L,T,E} dims + ground-truth formula
      │  generate()         synthetic data over FSReD-like uniform ranges
      ▼
nondimensionalize()         π-groups → dimensionless terminals X_pi
(dimensions.py does         target → dimensionless y* = y / Π xᵢ^αᵢ
 the linear algebra)
      ▼
run_gp() (gp.py)            evolve EML trees over the terminals; every
      │                     candidate's constants fitted by fitting.py
      ▼                     (bounded least squares, restarts, memoized)
best Individual             tree + fitted constants + NRMSE
```

The two spec layers stay separated: `gp.py` (structure) knows nothing about
`scipy`; `fitting.py` (numbers) knows nothing about populations.

## Status

The operator set is `eml` + `mul`/`div` (D9), with idiom seeding of the
initial population (D10); pure-eml v1 behaviour is `--ops eml --no-idioms`.

| problem | result |
|---|---|
| `I.29.4` (k = ω/c) | solved by dimensional analysis alone — y* ≡ 1, NRMSE 1e-16 |
| `I.12.1` (F = μN) | reduces to y* = μ, found immediately, NRMSE 1e-16 |
| `toy.log` (5 − ln x) | exact: `eml(1.609, x)`, e^1.609 = 5 |
| `toy.exp` (e^−x) | exact via degenerate-constant idiom, NRMSE 1e-10 |
| `toy.prod` (x₁x₂) | pure eml: hopeless (probe ~0.35); with mul: exact, NRMSE 0.0 |
| `I.6.20` (Gaussian) | pure eml: NRMSE 4.7e-3, size 23; with D9+D10: **exact** — `0.3989·π·exp(−0.5π²)` recovers 1/√(2π) and −½, NRMSE 6e-16 |
| `I.39.22` (P = nkbT/V) | temperature as energy (D7): y* = PV/T = n·kb, exact on real data |
| `I.12.2` (Coulomb) | charge as (E·L)^½ (D7): y* = Fr²/q1² = (q2/q1)/4πε, exact on real data, 1/(4π) recovered |

Synthetic and real (`--real`) data give identical recoveries on every
equation tested.

`experiments/probe_expressiveness.py` measures the eml-basis bottleneck
directly (D6): pure eml at depth ≤ 5 plateaus at NRMSE ≈ 0.2–0.6 on
`x·y`, `x/y`, `x²`; with `--ops eml,mul,div` all three are exact
single-node solutions. eml earns its keep on exp/log structure; mul/div
carry the multiplicative load.

## Handoff notes (for the next contributor, human or model)

Invariants to preserve:

- Everything past `nondimensionalize()` is dimensionless. Never feed raw
  dimensioned columns to `run_gp`.
- Trees are immutable; `replace()` returns a copy. GP relies on this.
- Constants bind to `Const` leaves in **preorder**; `evaluate`, `to_math`
  and `fit_constants` must agree on that ordering.
- `to_str(tree)` (no names) is the fitness-cache key — it must stay a
  function of structure only.
- Protected evaluation: exp clipped at ±700, ln(≤0) → NaN → inf NRMSE.
  Don't "fix" NaNs into numbers; the fitness layer needs them.

Where v2 work plugs in:

- **More equations**: extend `PROBLEMS` — needs only dims + ranges + formula,
  and real data comes free via `--real` (`paco/dataset.py` pulls the PMLB
  mirror, maps columns by name, and verifies the data against the formula
  before use — a failed check means a mis-entered problem, not a soft
  warning). If PMLB's name differs from the paper key, set `Problem.pmlb`
  (e.g. paper `I.6.20` is PMLB `feynman_I_6_2`). Temperature and charge
  equations work via the derived types in `feynman.py` (`TEMPERATURE`,
  `CHARGE`, and the `KNOWN_DIMS` name table — see D7); constants sampled
  as data columns (`kb`, `epsilon`, …) are typed dimensionless.
- **New operators**: add a node class in `tree.py`, register it in
  `BINARY`/`OP_CLASSES`, extend `evaluate`/`to_str`/`to_math` — everything
  else (GP, fitting, tests' preorder-const invariant) is operator-agnostic.
  Note D9: terminals stay dimensionless π-groups; don't reintroduce raw
  dimensioned leaves without reading that decision first.
- **New idioms**: append to `paco/idioms.py`; they're seeds, not
  constraints, so the only cost of a bad one is a population slot.
- **Sign/positivity typing**: structural guarantee that eml's ln-side is
  positive (D3).
- **Momentum-only basis experiment**: swap the `BASIS` tuple and dimension
  vectors in `dimensions.py`; everything downstream is basis-agnostic.
