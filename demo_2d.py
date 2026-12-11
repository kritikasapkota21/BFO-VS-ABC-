"""
Live visual demo: BFO vs ABC searching the same 2-D landscape
=============================================================
Both algorithms are the SAME implementations used in the statistical experiment
(bfo_vs_abc.py), run on a 2-D version of a benchmark function with the same
number of function evaluations and the same initial population.

  Top row   : the landscape (light grey; darker = higher) with the most recent
              evaluated points of each algorithm (fading trail), the best point
              found so far (diamond) and the true optimum (black star).
  Bottom row: best error found so far versus function evaluations (log scale).

Usage
  python demo_2d.py                          # opens a live animation window
  python demo_2d.py --function Ackley        # another landscape
  python demo_2d.py --save demo.gif          # save the animation instead
  python demo_2d.py --png final_frame.png    # also save a still of the last frame

If your Python has no GUI window available (for example a remote or headless
session) the animation is saved to demo.gif automatically.

Note: this is an illustration. The statistical comparison (30 runs, 6 functions,
D = 10/30/50) is produced by bfo_vs_abc.py and make_report.py.
"""
import argparse
import os

import matplotlib
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.gridspec import GridSpec

from bfo_vs_abc import (ABC_BASE, BFO_BASE, FUNC_ORDER, BudgetExhausted, Problem,
                        abc, bfo)

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
COL = {"BFO": "#257de0", "ABC": "#f47230"}
FLOOR = 1e-12


class TracingProblem(Problem):
    """Problem that remembers every point it is asked to evaluate."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.xs, self.fs = [], []

    def __call__(self, x):
        f = super().__call__(x)            # raises BudgetExhausted before anything is stored
        self.xs.append(np.array(x, dtype=float))   # copy: the algorithms reuse their arrays
        self.fs.append(f)
        return f


def run_traced(alg, fname, budget, seed, params):
    prob = TracingProblem(fname, 2, budget)
    # same seed for both algorithms -> identical initial population of 30 individuals
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    try:
        (abc if alg == "ABC" else bfo)(prob, rng, **params)
    except BudgetExhausted:
        pass
    xs, fs = np.array(prob.xs), np.array(prob.fs)
    return prob, xs, fs, np.minimum.accumulate(fs)


def optimum(prob):
    z_star = {"Rosenbrock": 1.0, "Schwefel": 420.9687462275036}.get(prob.name, 0.0)
    return prob.shift + z_star - prob.offset


def landscape(prob, n=140):
    g = np.linspace(prob.lb, prob.ub, n)
    Z = np.array([[prob.fn(np.array([x, y]) - prob.shift + prob.offset) for x in g] for y in g])
    return g, np.log10(1.0 + Z)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--function", default="Rastrigin", choices=FUNC_ORDER)
    ap.add_argument("--budget", type=int, default=4000, help="function evaluations per algorithm")
    ap.add_argument("--per-frame", type=int, default=40, help="evaluations shown per animation frame")
    ap.add_argument("--trail", type=int, default=45, help="how many recent evaluations stay visible")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--save", help="save the animation (.gif) instead of opening a window")
    ap.add_argument("--png", help="also save a still image of the last frame")
    args = ap.parse_args()

    # BFO: step size 1 % of the range (the value tuned for the main experiment);
    # ABC: textbook limit = SN * D.  Everything else as in bfo_vs_abc.py.
    params = {"BFO": dict(BFO_BASE, c_frac=0.01), "ABC": dict(ABC_BASE, limit_factor=1.0)}
    tr = {a: run_traced(a, args.function, args.budget, args.seed, params[a]) for a in ("BFO", "ABC")}
    prob0 = tr["BFO"][0]
    xstar = optimum(prob0)
    g, Z = landscape(prob0)
    n_frames = args.budget // args.per_frame
    land = LinearSegmentedColormap.from_list("land", ["#ffffff", "#b3b3b3"])
    levels = np.unique(np.quantile(Z, np.linspace(0, 1, 26)))     # equal-area bands keep the bumps visible

    fig = plt.figure(figsize=(11.5, 7.6))
    gs = GridSpec(2, 2, height_ratios=[3.2, 1.5], hspace=0.32, wspace=0.12)
    axes = {"BFO": fig.add_subplot(gs[0, 0]), "ABC": fig.add_subplot(gs[0, 1])}
    ax_c = fig.add_subplot(gs[1, :])
    fig.text(0.012, 0.985, f"BFO vs ABC on the 2-D {args.function} function", fontsize=13,
             fontweight="bold", va="top")
    fig.text(0.012, 0.947, f"Same landscape, same initial population, same budget of {args.budget:,} "
             "function evaluations. Dots = recent evaluations, diamond = best so far, star = true optimum.",
             fontsize=9, va="top", color=INK2)

    trail_sc, best_pt = {}, {}
    for alg, ax in axes.items():
        ax.contourf(g, g, Z, levels=levels, cmap=land)
        ax.plot(*xstar, marker="*", ms=15, color=INK, mec="white", mew=1, ls="none", zorder=4)
        trail_sc[alg] = ax.scatter([], [], s=34, zorder=3, linewidths=0)
        (best_pt[alg],) = ax.plot([], [], marker="D", ms=9, color=COL[alg], mec="white", mew=1.6,
                                  ls="none", zorder=5)
        ax.set_xlim(prob0.lb, prob0.ub)
        ax.set_ylim(prob0.lb, prob0.ub)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=8, colors=INK2)
        for sp in ax.spines.values():
            sp.set_color("#c2c2c2")

    fe_axis = np.arange(1, args.budget + 1)
    lines = {}
    for alg in COL:
        (lines[alg],) = ax_c.plot([], [], color=COL[alg], lw=2, label=alg)
    ax_c.set_xlim(0, args.budget)
    all_best = np.maximum(np.concatenate([tr[a][3] for a in COL]), FLOOR)
    ax_c.set_yscale("log")
    ax_c.set_ylim(max(all_best.min() / 3, FLOOR / 3), all_best.max() * 3)
    ax_c.set_xlabel("function evaluations", color=INK2, fontsize=9)
    ax_c.set_ylabel("best error so far", color=INK2, fontsize=9)
    ax_c.grid(axis="y", color=GRID, lw=0.8)
    ax_c.tick_params(labelsize=8, colors=INK2)
    for side in ("top", "right"):
        ax_c.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax_c.spines[side].set_color("#c2c2c2")
    ax_c.legend(loc="upper right", frameon=False, fontsize=9, ncol=2)

    def draw(frame):
        n = min((frame + 1) * args.per_frame, args.budget)
        for alg, ax in axes.items():
            _, xs, fs, best = tr[alg]
            lo = max(0, n - args.trail)
            pts = xs[lo:n]
            rgba = np.tile(to_rgba(COL[alg]), (len(pts), 1))
            rgba[:, 3] = np.linspace(0.12, 0.95, len(pts))
            trail_sc[alg].set_offsets(pts)
            trail_sc[alg].set_facecolors(rgba)
            ib = int(np.argmin(fs[:n]))
            best_pt[alg].set_data([xs[ib, 0]], [xs[ib, 1]])
            ax.set_title(f"{alg}   |   evaluations {n:,}   |   best error {best[n - 1]:.3g}",
                         loc="left", fontsize=10, color=INK)
            lines[alg].set_data(fe_axis[:n], np.maximum(best[:n], FLOOR))
        return []

    draw(n_frames - 1)
    if args.png:
        fig.savefig(args.png, dpi=170)
        print("saved", args.png)

    interactive = matplotlib.get_backend().lower() not in (
        "agg", "pdf", "svg", "ps", "cairo", "template", "module://matplotlib_inline.backend_inline")
    save = args.save or (None if interactive else "demo.gif")
    if save and not args.save:
        print("No GUI window available in this Python session; saving the animation to", save)

    anim = FuncAnimation(fig, draw, frames=n_frames, interval=70, blit=False, repeat=True)
    if save:
        anim.save(save, writer=PillowWriter(fps=14), dpi=80)
        print("saved", os.path.abspath(save))
    else:
        plt.show()


if __name__ == "__main__":
    main()
