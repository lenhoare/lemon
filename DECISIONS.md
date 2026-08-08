# Design decisions (v1)

The spec asked for the eml/dimension interaction to be decided explicitly,
not guessed silently. These are the calls v1 commits to, with reasons.
None are irreversible; each notes its escape hatch.

## D1 — Option (b), sharpened into Buckingham-π terminals

Spec option (b) — "only ratios of like-dimensioned quantities ever reach
eml, enforced by construction" — is adopted, in its rigorous general form:

- Dimensionless terminals are the **π-groups** of the input variables: a
  basis of the rational nullspace of the 3×n dimension matrix
  (`paco.dimensions.pi_groups`). A ratio of two like-dimensioned variables
  is the simplest special case; π-groups also cover combinations like
  `q²/(E·L)` that plain pairwise ratios miss.
- The target is nondimensionalized the same way: `y* = y / Π xᵢ^αᵢ` with α
  solved from the dimension matrix (`target_scaling`). Any particular
  solution differs from another by a π-group, so the choice doesn't matter.
- If the target's dimension is not in the span of the inputs', that is a
  **hard error** — Buckingham's theorem says it can't happen for a genuine
  physical equation, so it signals a mis-entered problem, not a case to
  handle.

Consequence worth being honest about: since eml only accepts and produces
dimensionless values, **every node above the leaves is dimensionless** — the
"dimensional type propagation during search" from the spec collapses into
this one pre-search reduction step. The pruning is real (it removes
rank-of-dimension-matrix degrees of freedom before search starts, and makes
invalid trees unrepresentable rather than rejected), but it happens once, in
`nondimensionalize()`, not incrementally inside the GP loop. A per-node type
system only becomes meaningful again if v2 adds dimension-transparent
operators (×, /) alongside eml.

## D2 — No raw Planck-ratio terminals (numerics)

The spec's `L/T/E` terminals as literal Planck-unit normalizers would put
values like `x/ℓ_P ≈ 10³⁵` into the tree; one pass through eml's exp side
overflows anything like that. π-groups of the data keep all terminal values
O(1). The `{L,T,E}` Planck basis survives as the *coordinate system* for
dimension vectors (with `Fraction` exponents). If a v2 problem genuinely
needs an absolute scale (fundamental constants matter, e.g. quantum
gravity-adjacent forms), add Planck ratios back as opt-in terminals and
feed them through ln early.

## D3 — Domain handling is numeric, not typed (v1)

`ln` needs positive input, but eml outputs can be ≤ 0, so closure fails:
random trees can hit invalid domains. v1 handles this at evaluation time —
exp clipped at |x| ≤ 700, `ln(y ≤ 0) → NaN`, NaN → infinite NRMSE (a large
finite residual during constant-fitting so the optimizer can escape).
A *sign/interval type system* that proves positivity structurally — the
natural sibling of the dimensional types — is a good v2 project.

## D4 — The grammar needed input variables

The spec grammar `S → 1 | L | T | E | c_i | eml(S,S)` generates only
constants and can't regress functions of data. v1's terminal set is
`1 | π₁..π_k | c_i`, where π-groups are how the dataset's variables enter.

## D5 — Constant fitting: bounded least squares with restarts

Constants sit inside exp/ln towers → multimodal, ill-conditioned fits.
`scipy.optimize.least_squares`, bounds |c| ≤ 30, a zero start plus random
restarts, memoized per tree structure. The ±30 bound is load-bearing:
`exp(-30) ≈ 1e-13` is exactly how eml trees "switch off" the exp term to
reach pure -ln / reciprocal behaviour (observed in practice on toy.exp).

## D6 — The core scientific risk: eml vs multiplicative physics

Feynman equations are dominated by products and powers, and eml is
exp/ln-additive. Products are reachable only through nested towers
(`u·v = exp(ln u + ln v)`, each ln costing an eml with a degenerate
constant), so exact recovery of even `x·y` needs depth ~4–6 with extreme
constants — findable-by-GP is an open empirical question, which
`experiments/probe_expressiveness.py` measures cheaply. Run it before
big sweeps; if depth-5 random search can't get NRMSE ≲ 1e-2 on `x·y`,
v2 options are (i) add a product/ratio operator, (ii) seed the population
with known eml idioms (e.g. `1/y = eml(eml(c→-∞, y), 1)`), or (iii) accept
approximate recovery as the success criterion.

**Resolved (2026-08-08, same day):** the probe measured pure-eml depth-5
random search at NRMSE 0.35 on `x·y`, 0.61 on `x/y`, 0.22 on `x²` —
confirming the risk — so options (i) and (ii) were both adopted (D9, D10).
With mul/div, all three multiplicative targets are exact (a single node),
and I.6.20 went from a size-23 NRMSE 4.7e-3 approximation to the exact
Gaussian at NRMSE 6e-16. Pure-eml search remains available for comparison
runs via `--ops eml` / `GPConfig(operators=("eml",))`.

## D7 — temperature and charge are DERIVED types, not new base dimensions

(Originally flagged as a blocker; resolved 2026-08-08 per Len's direction:
natural units, no change to the {L,T,E} basis.)

- **Temperature**: kB = 1, so temperature IS energy — `TEMPERATURE = ENERGY`
  in `feynman.py`. Standard theoretical-physics convention (temperatures
  quoted in eV).
- **Charge**: Gaussian/Heaviside-Lorentz units — from F = q²/r²,
  `[q] = (E·L)^½`. Half-integer exponents were legal since v1 (Fraction
  exponents, D2), so no propagation changes were needed.
- **kb, epsilon and friends**: FSReD samples physical constants as data
  columns (uniform 1–5), so they cannot be numerically pinned to 1 on real
  data. The natural-units convention acts where it matters: they are typed
  as **pure numbers** (dimensionless variables), so they enter the search
  as ordinary π terminals — never as new dimensions and never as fitted
  c_i constants. In synthetic problems of our own they are simply omitted.
- `KNOWN_DIMS` in `feynman.py` records the natural-units dimension for the
  common FSReD symbol names as an authoring aid; Problem entries stay
  explicit because FSReD overloads names ('T' is also a period, 'c' is
  sometimes a generic constant) and the loader's formula check catches any
  mis-typed entry.

Verified on real FSReD data: I.39.22 (ideal gas, temperature) reduces to
y* = P·V/T = n·kb, exact; I.12.2 (Coulomb, charge) reduces to
y* = F·r²/q1² = (q2/q1)/(4πε), exact with 1/(4π) recovered numerically.

## D8 — v1 data is synthetic from ground-truth formulas

`paco.feynman.generate()` samples uniform ranges approximating FSReD and
evaluates the true formula — same recipe FSReD used, zero download
dependency.

**Upgraded (2026-08-08):** `paco/dataset.py` now loads the real FSReD data
from the PMLB mirror (`--real`), cached in `./data/`. Three sub-decisions:
columns are mapped by *name*, never position (PMLB's order differs from
ours — verified: `feynman_I_6_2` is `sigma, theta`); every load is checked
against the ground-truth formula at 1e-8 relative tolerance and a mismatch
is a hard error; and PMLB renames some equations, handled by the
`Problem.pmlb` override (paper `I.6.20` = PMLB `feynman_I_6_2`). All three
Feynman problems reproduce their synthetic-data results exactly on real
data. Synthetic remains the default (fast, offline, controllable ranges).

## D9 — mul/div operators act over dimensionless terminals only

`Mul` and `Div` nodes (paco.tree) resolve D6-(i). Deliberately, terminals
remain the dimensionless π-groups — raw dimensioned variables are NOT
reintroduced as leaves, even though ×/÷ could combine them legally. Reason:
the π reduction is the project's pruning win; dimensioned leaves would
re-expand the search space by exactly the degrees of freedom Buckingham
removed, and would force a per-node dimension checker for no expressiveness
gain (any dimensionally-valid tree over raw variables is expressible over
π-groups). So the whole tree stays dimensionless and typeless. Revisit only
if a v2 experiment specifically wants to test search over dimensioned
leaves against this baseline. Division by zero → non-finite → infinite
NRMSE, same protection philosophy as D3.

## D10 — idiom seeding of the initial population

Resolves D6-(ii): `paco.idioms` injects known-useful motifs (log law,
exponential, reciprocal, Gaussian kernel, x-weighted Gaussian, pairwise
ratios/products), instantiated per terminal, as up to a quarter of the
initial population (`GPConfig.seed_idioms`, on by default). Seeds compete
on fitness like any individual — a useless idiom costs one population slot
for one generation. This is knowledge injection, not constraint: the search
space is unchanged. Measured effect: I.6.20's exact form is the x-weighted
Gaussian idiom, so it is now solved at generation 0.
