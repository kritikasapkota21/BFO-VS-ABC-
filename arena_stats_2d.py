"""
How do the two algorithms behave on the SAME small 2-D setting that the Foraging Arena shows?

Runs the arena's exact configuration (D = 2, 4000 evaluations, BFO Nc = 10 / c = 0.01, ABC limit = 0.3 x SN x D)
for 30 different seeds on every benchmark function and counts how often each algorithm finishes with the
lower error.  The same step-wise engines are used as in the arena (verify_engine.py proves they equal the
batch code used for the report), so a "round" here is exactly a round you can watch on screen.

    python arena_stats_2d.py            # prints a table and writes arena_2d_summary.md   (about 1 minute)

This is an ILLUSTRATION of the 2-D case.  The report's conclusions come from the 30-run, D = 10/30/50
experiment (results_summary.md).
"""
import argparse
import os

import numpy as np
from scipy.stats import mannwhitneyu

from bfo_vs_abc import FUNC_ORDER, Problem
from foraging_engine import ABCEngine, BFOEngine

HERE = os.path.dirname(os.path.abspath(__file__))


def run(engine, prob):
    while prob.count < prob.budget:
        if engine.next_event() is None:
            break
    return prob.best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--budget", type=int, default=4000)
    ap.add_argument("--bfo-nc", type=int, default=10)
    ap.add_argument("--bfo-step", type=float, default=0.01)
    ap.add_argument("--abc-limit", type=float, default=0.3)
    a = ap.parse_args()

    head = (f"Arena setting: D = 2, {a.budget} evaluations, BFO Nc = {a.bfo_nc} / step = {a.bfo_step} x range, "
            f"ABC limit = {a.abc_limit} x SN x D, {a.seeds} seeds per function")
    rows = ["| Function | ABC won | BFO won | draw | median final error BFO | median final error ABC | rank-sum p |",
            "|---|---|---|---|---|---|---|"]
    print(head)
    tot = [0, 0, 0]
    for fn in FUNC_ORDER:
        fb, fa, w = [], [], [0, 0, 0]
        for seed in range(1, a.seeds + 1):
            def rng():
                return np.random.default_rng(np.random.SeedSequence([seed, FUNC_ORDER.index(fn), 2, 0]))
            pb, pa = Problem(fn, 2, a.budget), Problem(fn, 2, a.budget)
            vb = run(BFOEngine(pb, rng(), c_frac=a.bfo_step, Nc=a.bfo_nc, Nre=4), pb)
            va = run(ABCEngine(pa, rng(), limit_factor=a.abc_limit), pa)
            fb.append(vb)
            fa.append(va)
            if vb == va or max(va, vb) <= 1e-9:      # same rule as the arena's "round complete" screen
                w[2] += 1
            elif va < vb:
                w[0] += 1
            else:
                w[1] += 1
        p = mannwhitneyu(fa, fb, alternative="two-sided").pvalue
        for i in range(3):
            tot[i] += w[i]
        rows.append(f"| {fn} | {w[0]} | {w[1]} | {w[2]} | {np.median(fb):.2e} | {np.median(fa):.2e} | {p:.1e} |")
        print(rows[-1])
    rows.append(f"| **all** | **{tot[0]}** | **{tot[1]}** | **{tot[2]}** | | | |")
    print(rows[-1])
    out = os.path.join(HERE, "arena_2d_summary.md")
    with open(out, "w") as fh:
        fh.write("# Arena setting (D = 2): how often each algorithm wins a round\n\n" + head + "\n\n"
                 + "\n".join(rows) + "\n\nThis is a 2-D illustration. The report's conclusions rest on the 30-run experiment at "
                 "D = 10, 30 and 50 (`results_summary.md`), where ABC is significantly better on all six functions.\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
