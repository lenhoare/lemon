"""PACO: symbolic regression over eml(x, y) = exp(x) - ln(y) trees
with dimensionally-typed terminals.

Layer map (keep these cleanly separated, per project_spec.md):

    dimensions.py  -- dimensional algebra over the {L, T, E} Planck basis;
                      Buckingham-pi group construction (decision D1)
    feynman.py     -- benchmark problems: variables + dims + data generation,
                      and the nondimensionalization step that turns a raw
                      problem into (dimensionless terminals, dimensionless target)
    tree.py        -- EML expression trees: node types, evaluation, GP utilities
    fitting.py     -- numeric layer: fit free constants c_i, NRMSE
    gp.py          -- structural layer: the evolutionary search loop
    run.py         -- CLI gluing it all together (python -m paco.run)

See DECISIONS.md for the design decisions v1 committed to.
"""

__version__ = "0.1.0"
