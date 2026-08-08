# PACO, explained for scientists who aren't physicists

PACO is a computer program that **rediscovers physics formulas from raw data
tables** — you hand it a spreadsheet of measurements (columns of numbers), and
it comes back with an equation like *f = e^(−θ²/2σ²) / √(2π)σ*, having never
been told the answer. The field is called *symbolic regression*: instead of
fitting parameters inside a formula someone chose (ordinary regression), it
searches for the formula itself.

It does this with two tricks: **unit bookkeeping** to shrink the haystack
before searching, and **evolution by natural selection** to do the searching.
The second one is your home turf.

## The complete parts list

Every formula PACO can express is a tree built from exactly these pieces —
nothing else exists in its universe.

**Terminals** (the leaves of the tree — where numbers come from):

| terminal | what it is |
|---|---|
| `1` | the literal number one |
| `π₁, π₂, …` | *dimensionless ratios* of the measured variables — e.g. θ/σ, q₁/q₂, or n. These are the only way real data enters a formula (more below) |
| `c` | a free constant with no preset value — the search decides *where* a constant sits; a curve-fitter decides *what* it equals |

**Operators** (the branch points — each combines two sub-formulas):

| operator | meaning | why it's there |
|---|---|---|
| `eml(x, y)` | e^x − ln(y) | the strange one — the research question itself |
| `mul(x, y)` | x · y | added after experiments showed eml alone can't do multiplication well |
| `div(x, y)` | x / y | ditto, for ratios |

That's it: three leaf types, three operators. The Gaussian bell curve, drawn
as one of these trees, looks like:

```
            mul
           /   \
        mul     eml ── "exp(...)"
       /   \    /  \
      c     π  mul  1
               /  \
              c   mul
                  /  \
                 π    π        →  c₁·π · e^(c₂·π²)
```

The search found this shape, and the curve-fitter then discovered
c₁ = 0.3989… = 1/√(2π) and c₂ = −0.5 — the textbook constants, recovered
from data alone.

## Trick one: unit bookkeeping (why the leaves are ratios)

You can't add three metres to five seconds — the sentence doesn't mean
anything. Physicists exploit this ruthlessly: a theorem (Buckingham's
π-theorem, hence the leaf names) says any genuine physical law can be
rewritten so it only relates **dimensionless combinations** of the variables
— pure numbers, like the ratio of two lengths.

So before any searching, PACO does linear algebra on the *units* of the
measured columns and rewrites the problem in those combinations. Two payoffs:

- **The haystack shrinks.** An equation with four raw variables might reduce
  to two ratios — the space of candidate formulas collapses.
- **Nonsense becomes unwritable.** Formulas that add metres to seconds can't
  even be constructed, so no search time is wasted rejecting them.

Sometimes the bookkeeping *is* the whole answer: for the wave-number equation
k = ω/c, the units admit only one dimensionless combination, it equals 1, and
the "search" is over before it starts. (Biology analog: allometric scaling —
once you plot metabolic rate per unit mass^b, the residual relationship is
between pure numbers, and half the structure was in the units all along.)

A pleasing detail: temperature and electric charge don't need their own unit
categories. In physicists' "natural units", temperature *is* an energy
(Boltzmann's constant set to 1) and charge is √(energy × length). PACO's
whole unit system runs on just length, time, and energy.

## Trick two: evolution (the part you already know)

The search maintains a **population of ~300 candidate formulas** and runs
honest-to-goodness selection on them, generation after generation:

- **Fitness** — how well does the formula predict the data? Plus a small
  penalty per node, so between two equally accurate formulas, the shorter
  one wins (parsimony pressure — the program's Occam's razor).
- **Selection** — tournaments: sample a few candidates, the fittest breeds.
- **Recombination** — crossover: snip a branch from one parent tree, graft
  it onto another. A useful sub-formula (a "gene" like e^(c·π²)) can spread
  through the population independently of the junk around it.
- **Mutation** — replace a random branch with a fresh random one.
- **Elitism** — the best few survive unchanged into the next generation.

One deliberate intervention, and the analogy holds up: the starting
population isn't fully wild-type. We **seed it with known-useful motifs**
(the log law, the exponential decay, the bell curve kernel) — like founding
a breeding program with proven lines instead of wild stock. The seeds get no
protection: if a motif doesn't help on this dataset, it's outcompeted and
gone in a generation.

Separately from all this structural evolution, whenever a candidate contains
`c` leaves, a standard curve-fitter (least squares) finds their best values
before the candidate is scored. Structure is evolved; numbers are fitted.
Different tools for different jobs.

## So why the weird `eml` operator?

Most formula-search tools give the search a big toolkit: +, −, ×, ÷, exp,
ln, sin, √… PACO is an experiment in minimalism: **how far can you get with
almost nothing?** `eml(x, y) = e^x − ln(y)` is a single odd operator that
smuggles in exponentials, logarithms, and subtraction all at once — and with
clever nesting it can *imitate* much more (it makes reciprocals by driving
one of its constants toward −∞, which we've watched it discover on its own).

Measured answer so far: eml is genuinely good at exponential/logarithmic
structure and genuinely bad at plain multiplication — random search over
eml-only trees couldn't crack even x·y (best error ~35%). That's why × and ÷
were added back, after which previously-impossible equations fell to machine
precision. Negative results, promptly acted on.

## What it has rediscovered so far, from data alone

| law | result |
|---|---|
| Wave number, k = ω/c | solved by unit bookkeeping alone — no search needed |
| Friction, F = μN | reduced to a single ratio by the bookkeeping |
| Gaussian bell curve | exact, including 1/√(2π) and the −½ |
| Ideal gas, P = nk_BT/V | exact (temperature-as-energy at work) |
| Coulomb's law | exact, including the 1/4π factor |

All confirmed on the real benchmark dataset physicists use for this
(the Feynman Symbolic Regression Database — 100k-row tables generated from
equations in the Feynman Lectures), not just on our own synthetic data.

*Jargon decoder: "NRMSE" in the project's output is just prediction error
scaled so 0 = perfect; the ~10⁻¹⁶ values in our results are machine
precision, i.e. exact. "GP" is genetic programming — the formula-breeding
loop above. "FSReD" is the benchmark dataset.*
