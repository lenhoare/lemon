"""Structural layer: evolutionary search over EML trees.

Plain generational GP with tournament selection, subtree crossover, subtree
mutation, elitism, and a parsimony penalty. Every candidate's constants are
fitted by paco.fitting before scoring; results are memoized by structural
string so re-discovered shapes cost nothing.

This layer never sees dimensions: terminals arrive already dimensionless
(pi-groups built in paco.feynman / paco.dimensions), so every tree it can
construct is dimensionally valid — invalid structures are unrepresentable
rather than rejected (the spec's "prune before evaluation" taken to its
limit for this grammar).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .fitting import fit_constants
from .idioms import idiom_trees
from .tree import DEFAULT_OPS, Node, depth, nodes, random_tree, replace, size, to_str


@dataclass
class GPConfig:
    pop_size: int = 300
    generations: int = 40
    max_depth: int = 8
    init_depth: tuple[int, int] = (1, 5)
    tournament_k: int = 5
    p_crossover: float = 0.7
    p_mutation: float = 0.25   # remainder is reproduction (cloning)
    parsimony: float = 1e-3    # fitness = nrmse + parsimony * size
    elitism: int = 5
    fit_restarts: int = 3
    tol: float = 1e-6          # stop when best NRMSE drops below this
    seed: int = 0
    operators: tuple[str, ...] = DEFAULT_OPS  # ("eml",) for pure-eml search
    seed_idioms: bool = True   # inject paco.idioms trees into the initial pop


@dataclass
class Individual:
    tree: Node
    consts: np.ndarray
    nrmse: float
    fitness: float


def _tournament(rng: np.random.Generator, pop: list[Individual], k: int) -> Individual:
    idx = rng.integers(len(pop), size=k)
    return min((pop[i] for i in idx), key=lambda ind: ind.fitness)


def _crossover(rng: np.random.Generator, a: Node, b: Node, max_depth: int) -> Node:
    donor_nodes = nodes(b)
    for _ in range(8):
        i = int(rng.integers(size(a)))
        sub = donor_nodes[int(rng.integers(len(donor_nodes)))]
        child = replace(a, i, sub)
        if depth(child) <= max_depth:
            return child
    return a


def _mutate(
    rng: np.random.Generator,
    a: Node,
    n_terminals: int,
    max_depth: int,
    ops: tuple[str, ...],
) -> Node:
    for _ in range(8):
        i = int(rng.integers(size(a)))
        child = replace(a, i, random_tree(rng, n_terminals, max_depth=3, ops=ops))
        if depth(child) <= max_depth:
            return child
    return a


def run_gp(
    X: np.ndarray,
    y: np.ndarray,
    config: Optional[GPConfig] = None,
    names: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> Individual:
    """Search for an EML tree fitting y from dimensionless terminals X.

    X has shape (n_samples, n_terminals); n_terminals may be 0 (constant-only
    grammar), which happens when dimensional reduction leaves no pi-groups.
    Returns the best Individual found.
    """
    config = config or GPConfig()
    rng = np.random.default_rng(config.seed)
    n_terminals = X.shape[1]
    cache: dict[str, tuple[np.ndarray, float]] = {}

    def score(tree: Node) -> Individual:
        key = to_str(tree)
        if key not in cache:
            cache[key] = fit_constants(tree, X, y, rng, restarts=config.fit_restarts)
        consts, err = cache[key]
        base = err if np.isfinite(err) else 1e9
        return Individual(tree, consts, err, base + config.parsimony * size(tree))

    lo, hi = config.init_depth
    seeds: list[Node] = []
    if config.seed_idioms:
        seeds = idiom_trees(n_terminals, config.operators)[: config.pop_size // 4]
    pop = [score(t) for t in seeds] + [
        score(
            random_tree(
                rng, n_terminals, int(rng.integers(lo, hi + 1)), ops=config.operators
            )
        )
        for _ in range(config.pop_size - len(seeds))
    ]

    for gen in range(config.generations):
        pop.sort(key=lambda ind: ind.fitness)
        best = pop[0]
        if verbose:
            print(
                f"gen {gen:3d}  nrmse={best.nrmse:.3e}  size={size(best.tree):3d}  "
                f"{to_str(best.tree, names)}"
            )
        if best.nrmse < config.tol:
            break

        new = pop[: config.elitism]
        while len(new) < config.pop_size:
            r = rng.random()
            if r < config.p_crossover:
                a = _tournament(rng, pop, config.tournament_k)
                b = _tournament(rng, pop, config.tournament_k)
                child = _crossover(rng, a.tree, b.tree, config.max_depth)
            elif r < config.p_crossover + config.p_mutation:
                a = _tournament(rng, pop, config.tournament_k)
                child = _mutate(rng, a.tree, n_terminals, config.max_depth, config.operators)
            else:
                child = _tournament(rng, pop, config.tournament_k).tree
            new.append(score(child))
        pop = new

    pop.sort(key=lambda ind: ind.fitness)
    return pop[0]
