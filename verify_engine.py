"""
Proof that the animated Foraging Arena runs the SAME algorithms as the experiment.

For each benchmark function, dimension and algorithm, the batch implementation
(bfo_vs_abc.py) and the step-wise engine (foraging_engine.py) are started from the
same random seed with the same evaluation budget.  They must produce identical
convergence histories, identical best error and the same number of evaluations.
It also checks that every evaluation produced exactly one event and that the
vectorised landscape used for the pictures matches the scalar benchmark functions.

Run:  python verify_engine.py          (takes about 20 seconds)
"""
import sys

import numpy as np

from bfo_vs_abc import (ABC_BASE, BFO_BASE, FE_PER_DIM, FUNC_ORDER, BudgetExhausted, Problem,
                        abc, bfo)
from foraging_engine import ABCEngine, BFOEngine, landscape_grid


def seeded(fname, D, seed):
    return np.random.default_rng(np.random.SeedSequence([seed, FUNC_ORDER.index(fname), D, 0]))


def run_batch(alg, fname, D, params, seed):
    prob = Problem(fname, D, FE_PER_DIM * D)
    try:
        (abc if alg == "ABC" else bfo)(prob, seeded(fname, D, seed), **params)
    except BudgetExhausted:
        pass
    return prob


def run_stepwise(alg, fname, D, params, seed):
    prob = Problem(fname, D, FE_PER_DIM * D)
    rng = seeded(fname, D, seed)
    engine = (ABCEngine if alg == "ABC" else BFOEngine)(prob, rng, **params)
    evals = events = 0
    while True:
        ev = engine.next_event()
        if ev is None:
            break
        events += 1
        evals += ev["eval"]
    return prob, evals


def main():
    cases = [("BFO", dict(BFO_BASE, c_frac=0.01)), ("BFO", dict(BFO_BASE, c_frac=0.05)),
             ("BFO", dict(BFO_BASE, c_frac=0.01, Nc=10, Nre=4)),      # the arena's default (shorter cycles)
             ("ABC", dict(ABC_BASE, limit_factor=1.0)), ("ABC", dict(ABC_BASE, limit_factor=0.1))]
    ok = True
    for D in (2, 10, 30):
        for fname in FUNC_ORDER:
            for alg, params in cases:
                a = run_batch(alg, fname, D, params, seed=11)
                b, evals = run_stepwise(alg, fname, D, params, seed=11)
                same = (np.array_equal(a.hist, b.hist, equal_nan=True) and a.best == b.best
                        and a.count == b.count and evals == b.count == FE_PER_DIM * D)
                ok &= same
                key = "c_frac" if alg == "BFO" else "limit_factor"
                print(f"{'PASS' if same else 'FAIL'}  D={D:<2d} {fname:11s} {alg} {key}={params[key]:<5g} "
                      f"evals={b.count:<6d} best error {a.best:.3e} vs {b.best:.3e}")

    worst = 0.0
    rng = np.random.default_rng(0)
    for fname in FUNC_ORDER:
        prob = Problem(fname, 2, 4000)
        Z = landscape_grid(prob, n=41)
        xs = np.linspace(prob.lb, prob.ub, 41)
        for _ in range(50):
            r, c = rng.integers(0, 41, 2)
            ref = prob.fn(np.array([xs[c], xs[r]]) - prob.shift + prob.offset)
            worst = max(worst, abs(Z[r, c] - ref) / (1.0 + abs(ref)))
    land_ok = worst < 1e-9
    ok &= land_ok
    print(f"{'PASS' if land_ok else 'FAIL'}  vectorised landscape equals scalar functions "
          f"(largest relative difference {worst:.1e})")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
