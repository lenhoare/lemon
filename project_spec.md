# PACO: EML Symbolic Regression with Dimensionally-Typed Terminals

## Core idea
Symbolic regression over trees built from a single binary operator,
`eml(x, y) = exp(x) - ln(y)`, plus a small set of dimensionally-typed
terminals. Dimensional consistency is enforced structurally during search
(not filtered post-hoc), which should prune the search space far more
aggressively than heterogeneous-operator tools like PySR or AI Feynman.

## Grammar
```
S -> 1
   | L (Planck length terminal)
   | T (Planck time terminal)
   | E (Planck energy terminal)
   | c_i (dimensionless empirical constant, fit not searched)
   | eml(S, S)
```

- Basis: **Planck units {L, T, E}** — chosen over full SI-7 as the minimal
  practical starting set. Momentum-only reduction is a noted v2 experiment,
  not attempted now (open question from prior discussion, unresolved).
- Every terminal carries a dimensional type (exponents over L, T, E).
- `eml` itself is NOT dimensionally transparent like +/× — exp and ln
  require dimensionless arguments. So each subtree feeding into `eml`
  must be normalised to dimensionless via ratio against a basis quantity,
  or the tree constructor must implicitly wrap dimensioned subtrees with
  an implied scale constant. **This needs a concrete decision in v1**
  (see Open Question below) — don't let Opus guess silently.

## Two-layer architecture
1. **Structural search** — evolutionary/GP search over EML trees with
   typed terminals, using dimensional-type propagation to reject invalid
   trees early (prune before evaluation, not after).
2. **Parameter fitting** — once a tree's dimensional type matches the
   target's, fit any free dimensionless constants (c_i) numerically
   against the dataset (e.g. via least squares / scipy.optimize).

Keep these two layers cleanly separated — structure search shouldn't need
to know about numerical fitting internals and vice versa.

## Benchmark / success criterion
- Target: Feynman Symbolic Regression benchmark (public dataset of ~100
  physics equations with known ground-truth forms).
- v1 success = GP loop + type checker running end-to-end on a handful of
  benchmark equations, recovering correct or dimensionally-equivalent forms
  for at least a few of them.
- Not required for v1: full benchmark sweep, comparison against PySR/AI
  Feynman baselines (that's the v2 "is this actually better" step).

## Open question to resolve before/at start of build
**How does `eml` interact with dimensioned quantities?** exp/ln are only
defined on dimensionless numbers, so every argument to `eml` in a typed
tree needs to resolve to dimensionless. Decide one of:
- (a) implicit normalisation: any dimensioned subtree is divided by its
  "natural" Planck-unit combination before entering eml, dimension carried
  separately in the type system, or
- (b) explicit ratio terminals only: trees are constructed such that only
  ratios of like-dimensioned quantities are ever passed to eml, and the
  grammar enforces this by construction.
(b) is probably simpler to implement correctly and is the recommended
default if no strong reason favours (a).

>> I favour b) here unless you disagree.

## Suggested stack
Python, given the existing GPU/quant stack (RTX 3060) and easy access to
scipy/numpy for the fitting layer. Tree search itself doesn't need GPU.

## Explicitly out of scope for v1
- Momentum-only reduced basis (v2)
- Publishable comparison against PySR / AI Feynman (v2)
- Full SI-7 basis
- Non-Feynman dataset
