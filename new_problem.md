# Adding a new equation to PACO

How to teach PACO a new physics equation and set it loose on real data.
No physics degree needed — just care with the units table. Ten minutes for
your first one, two for every one after.

## The whole job at a glance

1. **Pick an equation** from the benchmark's catalogue.
2. **Add one block of text** (a `Problem` entry) to `paco/feynman.py`.
3. **Run it**: `.venv/bin/python -m paco.run --problem <key> --real`
4. **Read the score.** PACO checks your entry against the real data before
   searching, so an honest mistake gets caught loudly, not silently.

## Step 1 — pick an equation

The benchmark is the *Feynman Symbolic Regression Database*: ~100 equations
from the Feynman Lectures, each with a table of 100,000 generated
measurements. The data lives in the PMLB collection — browse the names at
<https://github.com/EpistasisLab/pmlb/tree/master/datasets> (everything
starting `feynman_`). Paper key `I.14.3` ↔ dataset `feynman_I_14_3`.

Good first picks — products, powers, exponentials, logs:

- ✅ things like U = mgz, E = ½mv², radioactive-decay-shaped laws
- ⚠️ **skip equations containing sin, cos, arcsin** — PACO's operator set
  (`eml`, `mul`, `div`) has no trigonometry yet, so it can only approximate
  those, never recover them exactly
- ⚠️ skip equations where a variable can be zero or negative (angle
  differences, positions centred on 0) — the unit machinery takes fractional
  powers of the columns, so the loader refuses non-positive data
- ⚠️ more than ~6 variables gets slow; start smaller

## Step 2 — write the entry

Open `paco/feynman.py`, find the `PROBLEMS = {` dictionary, and add a block.
Here is a complete, working example — gravitational potential energy,
**U = m·g·z** — with every line explained:

```python
"I.14.3": Problem(
    key="I.14.3",                      # the paper's equation number
    formula="U = m*g*z",               # human-readable label (display only)
    variables=(
        # name MUST match the dataset's column header exactly.
        # The ranges are only used for synthetic data; 1-5 is the
        # benchmark's usual span, fine to copy.
        Variable("m", MASS, 1.0, 5.0),
        Variable("g", Dim.of(L=1, T=-2), 1.0, 5.0),   # acceleration
        Variable("z", LENGTH, 1.0, 5.0),
    ),
    target_name="U",
    target_dim=ENERGY,
    # The formula as actual code (v["name"] is that column of numbers).
    # This is CHECKED against the real data — get it wrong and the run
    # stops with a clear error rather than searching for nonsense.
    func=lambda v: v["m"] * v["g"] * v["z"],
),
```

### The units cheat sheet

Every variable needs its dimensional type. Ready-made names in `feynman.py`:

| type | use for |
|---|---|
| `DIMENSIONLESS` | pure numbers: counts, ratios, refractive indices, angles, and *constants that appear as data columns* (`kb`, `epsilon`, `alpha`) |
| `LENGTH`, `TIME`, `ENERGY` | the three base units |
| `MASS`, `FORCE`, `VELOCITY`, `FREQUENCY`, `VOLUME`, `PRESSURE` | common composites |
| `TEMPERATURE` | secretly just `ENERGY` (physicists set Boltzmann's k_B = 1) |
| `CHARGE` | secretly √(energy × length) (Gaussian units) |

Two conventions worth internalising (details in `DECISIONS.md`, D7):
temperature **is** energy, and charge is derived — you never invent new base
units, everything reduces to length, time, energy.

Need something not listed? Compose it with `Dim.of(L=…, T=…, E=…)` using
exponents. Work it out from a formula you know, e.g. acceleration is
distance/time² → `Dim.of(L=1, T=-2)`; Planck's constant is energy×time →
`Dim.of(T=1, E=1)`. The `KNOWN_DIMS` table in `feynman.py` already covers
most symbol names the benchmark uses — check there first, but glance at the
actual equation, because the benchmark reuses letters (`T` is usually
temperature but sometimes a period; when in doubt, trust the equation).

## Step 3 — run it

```bash
.venv/bin/python -m paco.run --problem I.14.3 --real
```

First run downloads the dataset (a few MB, cached in `data/` forever after).
Useful knobs:

| flag | effect |
|---|---|
| `--pop 500 --gens 80` | bigger, longer search for stubborn equations |
| `--n 2000` | more data rows (default 1000) |
| `--seed 7` | different random seed — worth trying before anything else |
| `--ops eml --no-idioms` | purist mode: the original single-operator experiment |
| *(omit `--real`)* | synthetic data generated from your `func` instead |

## Step 4 — read the output

```
pi terminals (none — constants only)     ← what survived the unit bookkeeping
target       y* = U/(m·g·z)              ← the dimensionless question being asked
...
best tree    c
NRMSE        2.3e-16                     ← the score
```

- **NRMSE below ~1e-9**: exact recovery, machine precision. (For I.14.3 the
  units alone force y* = 1 — the answer drops out before any evolution runs.
  A satisfying first result: the bookkeeping did all the work.)
- **NRMSE ~0.001–0.1**: found the right shape, approximately. Try more
  generations, a bigger population, another seed.
- **NRMSE above ~0.1**: didn't crack it. Possibly out of reach of the current
  operators (trig?), or the reduced form is genuinely deep.

## When it complains

Every error below is the system working as intended — loud and early:

| message | meaning | fix |
|---|---|---|
| `did not return a gzip file — wrong PMLB name?` | PMLB spells this equation differently | find the name in their dataset list, add `pmlb="feynman_..."` to your entry (e.g. paper `I.6.20` is their `feynman_I_6_2`) |
| `column mismatch — file has [...]` | your `Variable` names don't match the file's headers | the error prints the real headers; rename yours to match |
| `data disagrees with ground-truth formula` | your `func` isn't the equation that generated this data | recheck the formula against the FSReD catalogue — a misplaced factor of 2 or π, usually |
| `non-positive values in variable columns` | this equation's data includes zeros/negatives | not usable yet — pick another equation |
| `DimensionalInconsistency: target dimension is not in the span…` | one of your dimensional types is wrong | redo the units line by line; the target's units must be buildable from the inputs' |

That last error is Buckingham's theorem working as a spell-checker: a real
physical equation *always* passes, so failing means the entry is wrong, not
the physics.
