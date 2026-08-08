"""EML expression trees over dimensionless terminals.

Because eml(x, y) = exp(x) - ln(y) both requires and produces dimensionless
values, every interior node of a well-formed tree is dimensionless. The
dimensional type system therefore acts at *terminal construction* time
(paco.dimensions builds the pi-group terminals) and trees over those
terminals are dimensionally valid by construction — no post-hoc filtering,
per the spec, and no dimension checks needed here.

Node types:

    One       the literal constant 1 (the spec's `S -> 1`)
    PiVar(i)  the i-th dimensionless terminal (a pi-group of the inputs)
    Const     a free dimensionless constant c_i, fitted numerically; values
              are assigned to Const leaves in preorder by paco.fitting
    Eml(l, r) eml(l, r) = exp(l) - ln(r)
    Mul(l, r) l * r   (v2, decision D9: dimension-transparent helpers over
    Div(l, r) l / r    dimensionless terminals — everything stays typeless)

The active operator set is configurable (GPConfig.operators); pure-eml
search is `("eml",)`.

Domain handling (decision D3): ln needs a positive argument, but eml outputs
can be <= 0, so invalid regions are handled at evaluation time — exp is
clipped at |x| <= 700 to avoid overflow, and ln(y) for y <= 0 evaluates to
NaN, which the fitness layer punishes. A sign/interval *type* that proves
positivity structurally is a v2 idea, not attempted here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Sequence, Union

import numpy as np

EXP_CLIP = 700.0


@dataclass(frozen=True)
class One:
    pass


@dataclass(frozen=True)
class PiVar:
    index: int


@dataclass(frozen=True)
class Const:
    pass


@dataclass(frozen=True)
class Eml:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Mul:
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Div:
    left: "Node"
    right: "Node"


Node = Union[One, PiVar, Const, Eml, Mul, Div]

BINARY = (Eml, Mul, Div)
OP_CLASSES = {"eml": Eml, "mul": Mul, "div": Div}
DEFAULT_OPS = ("eml", "mul", "div")


# ---------------------------------------------------------------------------
# structure utilities

def size(node: Node) -> int:
    if isinstance(node, BINARY):
        return 1 + size(node.left) + size(node.right)
    return 1


def depth(node: Node) -> int:
    if isinstance(node, BINARY):
        return 1 + max(depth(node.left), depth(node.right))
    return 0


def count_consts(node: Node) -> int:
    if isinstance(node, BINARY):
        return count_consts(node.left) + count_consts(node.right)
    return 1 if isinstance(node, Const) else 0


def nodes(node: Node) -> list[Node]:
    """All nodes in preorder; list index is the node's preorder index."""
    out: list[Node] = []

    def go(n: Node) -> None:
        out.append(n)
        if isinstance(n, BINARY):
            go(n.left)
            go(n.right)

    go(node)
    return out


def replace(tree: Node, index: int, sub: Node) -> Node:
    """Copy of `tree` with the node at preorder position `index` replaced by `sub`."""
    counter = [0]
    found = [False]

    def go(n: Node) -> Node:
        i = counter[0]
        counter[0] += 1
        if i == index and not found[0]:
            found[0] = True
            return sub
        if isinstance(n, BINARY):
            return type(n)(go(n.left), go(n.right))
        return n

    return go(tree)


# ---------------------------------------------------------------------------
# evaluation

def eml(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """exp(x) - ln(y), protected: exp clipped, ln of non-positive -> NaN."""
    ex = np.exp(np.clip(x, -EXP_CLIP, EXP_CLIP))
    with np.errstate(invalid="ignore", divide="ignore"):
        ly = np.where(y > 0, np.log(np.where(y > 0, y, 1.0)), np.nan)
    return ex - ly


def evaluate(tree: Node, X: np.ndarray, consts: np.ndarray) -> np.ndarray:
    """Evaluate on X (n_samples, n_terminals); consts fill Const leaves in preorder."""
    n = X.shape[0]
    next_const = [0]

    def go(node: Node) -> np.ndarray:
        if isinstance(node, One):
            return np.ones(n)
        if isinstance(node, PiVar):
            return X[:, node.index]
        if isinstance(node, Const):
            v = float(consts[next_const[0]])
            next_const[0] += 1
            return np.full(n, v)
        if isinstance(node, Mul):
            return go(node.left) * go(node.right)
        if isinstance(node, Div):
            return go(node.left) / go(node.right)
        return eml(go(node.left), go(node.right))

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return go(tree)


# ---------------------------------------------------------------------------
# display

def to_str(tree: Node, names: Optional[Sequence[str]] = None) -> str:
    """Canonical structural form, e.g. 'eml(eml(c, x), 1)'. Cache key in gp.py."""
    if isinstance(tree, One):
        return "1"
    if isinstance(tree, PiVar):
        return names[tree.index] if names else f"x{tree.index}"
    if isinstance(tree, Const):
        return "c"
    op = {Eml: "eml", Mul: "mul", Div: "div"}[type(tree)]
    return f"{op}({to_str(tree.left, names)}, {to_str(tree.right, names)})"


def to_math(tree: Node, consts: np.ndarray, names: Optional[Sequence[str]] = None) -> str:
    """Readable exp/ln form with fitted constant values substituted."""
    next_const = [0]

    def go(node: Node) -> str:
        if isinstance(node, One):
            return "1"
        if isinstance(node, PiVar):
            return names[node.index] if names else f"x{node.index}"
        if isinstance(node, Const):
            v = float(consts[next_const[0]])
            next_const[0] += 1
            return f"{v:.4g}"
        if isinstance(node, Mul):
            return f"({go(node.left)} * {go(node.right)})"
        if isinstance(node, Div):
            return f"({go(node.left)} / {go(node.right)})"
        return f"(exp({go(node.left)}) - ln({go(node.right)}))"

    return go(tree)


# ---------------------------------------------------------------------------
# random generation (used by gp.py for init and mutation)

def random_leaf(rng: np.random.Generator, n_terminals: int) -> Node:
    if n_terminals == 0:
        return Const() if rng.random() < 0.5 else One()
    r = rng.random()
    if r < 0.6:
        return PiVar(int(rng.integers(n_terminals)))
    if r < 0.85:
        return Const()
    return One()


def random_tree(
    rng: np.random.Generator,
    n_terminals: int,
    max_depth: int,
    p_leaf: float = 0.3,
    ops: tuple[str, ...] = DEFAULT_OPS,
) -> Node:
    """Grow-method random tree of depth <= max_depth over the given operators."""
    if max_depth <= 0 or rng.random() < p_leaf:
        return random_leaf(rng, n_terminals)
    cls = OP_CLASSES[ops[int(rng.integers(len(ops)))]]
    return cls(
        random_tree(rng, n_terminals, max_depth - 1, p_leaf, ops),
        random_tree(rng, n_terminals, max_depth - 1, p_leaf, ops),
    )
