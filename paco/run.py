"""End-to-end CLI: problem -> data -> dimensional reduction -> GP -> report.

    python -m paco.run --list
    python -m paco.run --problem toy.log
    python -m paco.run --problem I.12.1 --gens 30 --pop 200 --seed 1
"""

from __future__ import annotations

import argparse

import numpy as np

from .feynman import PROBLEMS, generate, nondimensionalize
from .gp import GPConfig, run_gp
from .tree import size, to_math, to_str


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="paco", description=__doc__)
    parser.add_argument("--problem", help="problem key (see --list)")
    parser.add_argument("--list", action="store_true", help="list available problems")
    parser.add_argument("--n", type=int, default=1000, help="training samples")
    parser.add_argument("--pop", type=int, default=300)
    parser.add_argument("--gens", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ops", default="eml,mul,div",
        help="comma-separated operator set; use 'eml' for pure-eml (v1) search",
    )
    parser.add_argument("--no-idioms", action="store_true",
                        help="disable idiom seeding of the initial population")
    parser.add_argument("--real", action="store_true",
                        help="use the real FSReD dataset (PMLB mirror) instead of synthetic data")
    parser.add_argument("--data-dir", default="data",
                        help="cache directory for downloaded datasets")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.list or not args.problem:
        for key, p in PROBLEMS.items():
            print(f"{key:10s}  {p.formula}")
        return 0

    problem = PROBLEMS[args.problem]
    rng = np.random.default_rng(args.seed)
    if args.real:
        from .dataset import load_real

        X, y = load_real(problem, args.data_dir, n=args.n, rng=rng)
        data_desc = f"real FSReD via PMLB, {X.shape[0]} rows (formula check passed)"
    else:
        X, y = generate(problem, args.n, rng)
        data_desc = f"synthetic, {X.shape[0]} rows"
    X_pi, y_star, red = nondimensionalize(problem, X, y)

    print(f"problem      {problem.key}: {problem.formula}")
    print(f"data         {data_desc}")
    if problem.note:
        print(f"note         {problem.note}")
    print(f"variables    {', '.join(f'{v.name} [{v.dim}]' for v in problem.variables)}")
    terms = ", ".join(red.terminal_names) if red.terminal_names else "(none — constants only)"
    print(f"pi terminals {terms}")
    print(f"target       y* = {red.target_expr}")
    print()

    config = GPConfig(
        pop_size=args.pop,
        generations=args.gens,
        seed=args.seed,
        operators=tuple(args.ops.split(",")),
        seed_idioms=not args.no_idioms,
    )
    best = run_gp(X_pi, y_star, config=config, names=list(red.terminal_names),
                  verbose=not args.quiet)

    print()
    print(f"best tree    {to_str(best.tree, list(red.terminal_names))}")
    print(f"as math      {to_math(best.tree, best.consts, list(red.terminal_names))}")
    print(f"NRMSE        {best.nrmse:.4e}   (size {size(best.tree)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
