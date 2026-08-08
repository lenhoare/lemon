"""Known-useful seed trees ("idioms") injected into the initial population.

Decision D10: instead of waiting for GP to rediscover the standard eml
motifs (which require degenerate constants) and the common physics shapes,
we seed the initial population with them, instantiated over each terminal.
Seeds compete on fitness like everyone else — bad seeds die in a generation,
good ones become crossover donors, so the cost of a useless idiom is one
population slot.

Motifs and what they buy (c = fitted constant):

    eml(c, x)                         a - ln x            log laws
    eml(x, 1)                         exp(x)              pure exponential
    eml(eml(c, x), 1)                 A / x  (A = e^e^c)  reciprocal motif
    eml(eml(c, eml(x, 1)), 1)         A * exp(-x)         decaying exponential
    mul(c, x)                         c * x               linear scale
    mul(x, x)                         x^2                 square
    eml(mul(c, mul(x, x)), 1)         exp(c x^2)          Gaussian kernel
    mul(mul(c, x), eml(mul(c, mul(x, x)), 1))
                                      c x exp(c x^2)      x-weighted Gaussian
    div(x_i, x_j), mul(x_i, x_j)      pairwise ratio/product of terminals
"""

from __future__ import annotations

from .tree import Const, Div, Eml, Mul, Node, One, PiVar


def idiom_trees(n_terminals: int, ops: tuple[str, ...]) -> list[Node]:
    """Seed trees for the given terminal count, restricted to available ops."""
    has_eml = "eml" in ops
    has_mul = "mul" in ops
    has_div = "div" in ops
    trees: list[Node] = []

    for i in range(n_terminals):
        x = PiVar(i)
        if has_eml:
            trees += [
                Eml(Const(), x),
                Eml(x, One()),
                Eml(Eml(Const(), x), One()),
                Eml(Eml(Const(), Eml(x, One())), One()),
            ]
        if has_mul:
            trees += [Mul(Const(), x), Mul(x, x)]
            if has_eml:
                gauss = Eml(Mul(Const(), Mul(x, x)), One())
                trees += [gauss, Mul(Mul(Const(), x), gauss)]

    for i in range(n_terminals):
        for j in range(n_terminals):
            if i == j:
                continue
            if has_div:
                trees.append(Div(PiVar(i), PiVar(j)))
            if has_mul and i < j:
                trees.append(Mul(PiVar(i), PiVar(j)))

    return trees
