# Bacterial Foraging Optimization (BFO) vs Artificial Bee Colony (ABC)

A comparative simulation of two swarm-intelligence optimizers. Both algorithms are implemented from scratch in
Python/NumPy and compared with an equal budget of function evaluations on six standard benchmark functions.

There are two parts:

1. **The Foraging Arena** (`foraging_arena.py`): a live animated world. Real bacteria swim in a nutrient dish on the
   left, real bees fly between flowers on the right. Each creature *is* one candidate solution of the real algorithm.
2. **The experiment** (`bfo_vs_abc.py`, `make_report.py`): 30 independent runs per algorithm, function and dimension,
   with statistics, tables and figures. This is the evidence for the report.

**Result in one line:** ABC was significantly better than BFO on all six functions at D = 10, 30 and 50
(Wilcoxon rank-sum, p < 0.05; at D = 30, p < 1e-10 on every function).

---

## 1. Run it in VS Code

1. Install Python 3.9 or newer (3.13 was used for testing) and the *Python* extension for VS Code.
2. Unzip, then **File > Open Folder** and choose `BFO_vs_ABC_Simulation`.
3. Open a terminal (**Ctrl + `**) and install the libraries (a virtual environment is optional but tidy):

   ```
   # Windows                         # macOS / Linux
   py -m venv .venv                  python3 -m venv .venv
   .venv\Scripts\activate            source .venv/bin/activate
   pip install -r requirements.txt   pip install -r requirements.txt
   ```
4. In VS Code, pick the interpreter (Ctrl+Shift+P > *Python: Select Interpreter* > `.venv`).
5. Start the arena:

   ```
   python foraging_arena.py
   ```

   or press **F5** and choose *1. FORAGING ARENA* (the **Run and Debug** panel has a ready-made entry for every
   command in this file).

### The commands

| What | Command | Time |
|---|---|---|
| **Foraging Arena** (animated bacteria vs bees) | `python foraging_arena.py` | opens at once, one round about 40 s |
| Another landscape | `python foraging_arena.py --function Ackley` (also Sphere, Rosenbrock, Rastrigin, Griewank, Schwefel) | |
| Rounds start by themselves, score is kept | `python foraging_arena.py --auto` | |
| Faster / slower start | `python foraging_arena.py --speed 400` (evaluations per second) | |
| Record a video for slides (no window) | `python foraging_arena.py --headless --speed 200 --seconds 40 --record arena.mp4` | needs `ffmpeg` on the PATH; use `arena.gif` if you do not have it |
| Prove the arena runs the real algorithms | `python verify_engine.py` | about 1 min |
| Win rate of the arena setting over 30 seeds | `python arena_stats_2d.py` | about 1 min |
| Rebuild all tables and figures from the saved results | `python make_report.py` | about 1.5 min |
| Re-run the **whole experiment** from scratch | `python bfo_vs_abc.py all` then `python make_report.py` | about 5-10 min |
| Quick smoke test of the experiment | `python bfo_vs_abc.py test` | a few seconds |
| Older matplotlib 2-D demo | `python demo_2d.py` | about 20 s |

The saved results are in `results/`, so the figures and tables work immediately without re-running anything.
Re-running the experiment gives very similar numbers but not necessarily identical digits, because NumPy's
random-number routines can change slightly between versions. The numbers in this README and in
`results_summary.md` are from the saved run.

### Keys inside the arena

| Key | Action | Key | Action |
|---|---|---|---|
| SPACE | pause / resume | 1 - 6 | choose the function |
| RIGHT or `.` | one evaluation while paused (SHIFT = ten) | N | new round with a new random seed |
| UP / DOWN | speed (10 to 3200 evaluations/s) | R | replay the same seed (not scored) |
| T | trails on / off | O | true-optimum marker on / off |
| A | auto-rounds on / off | S | save a screenshot (PNG) into a `screenshots` folder |
| H | help overlay | ESC / Q | quit |

---

## 2. What you see in the Foraging Arena

Both worlds show the **same 2-D landscape** (a glow: brighter = lower, i.e. better, function value), start from
the **same random positions** and get the **same budget** of 4,000 function evaluations. They advance in lockstep, so
at any moment both have used the same number of evaluations.

| Left: BFO, the nutrient dish | Right: ABC, the meadow |
|---|---|
| Each **bacterium** is one candidate solution. Blue and bright = healthy, grey = unhealthy. | Each **flower** is one food source = one candidate solution. A flower wilts as it keeps failing to improve. |
| **Tumble**: it picks a new random direction (flagella flare out), then **swims** while the food gets richer. | **Employed bees** hover at their own flower and test a small change next to it (the thin line is the trial). |
| **Reproduction**: the healthiest half splits in two (gold ring), the weakest half fades and dies. | **Onlooker bees** wait at the hive, watch a waggle dance (gold halo) and choose flowers by nectar quality. |
| **Elimination-dispersal**: a few are swept away to a random place (expanding ring). | **Scout bees** (purple) replace a flower that has stopped improving by a random new one. |
| Ring colour of a trial: green = the tested point was better, red = worse. | Same ring colours. |

Under the arenas: live counters (tumbles, swim steps, splits, dispersals / accepted, rejected, scouts), the best
error found so far, a score board across rounds and a log-scale convergence chart with both curves.

### Is it the real algorithm, or just a drawing?

It is the real algorithm. `foraging_engine.py` contains BFO and ABC rewritten as **step-wise generators** that emit
one event per function evaluation (a tumble, a swim step, an employed-bee trial, ...). The arena animates those
events. `verify_engine.py` runs these step-wise engines and the batch code used for the experiment
(`bfo_vs_abc.py`) side by side, for all six functions, D = 2, 10 and 30, five parameter settings, and checks that
the whole convergence history, the best value and the evaluation count are identical: **90 algorithm cases plus the
landscape check, all pass**.

### What differs between the arena and the experiment (please say this when you present)

| | Foraging Arena | Experiment (report) |
|---|---|---|
| Dimension | D = 2 (so that it can be drawn) | D = 10, 30, 50 |
| Budget | 4,000 evaluations | 2000 x D (60,000 at D = 30) |
| Repetitions | one round at a time | 30 independent runs, Wilcoxon test |
| BFO chemotactic steps per reproduction (Nc) | 10 | 50 |
| ABC abandonment limit | 0.3 x SN x D (= 18) | 0.1 x SN x D (tuned) |
| BFO step size | 0.01 x range (the tuned value) | same |

Nc and the ABC limit are reduced in the arena **only for display**: with Nc = 50, BFO would not reach its first
reproduction or dispersal within 4,000 evaluations, and with the experiment's limit no scout bee would ever
appear in a 2-D round. Both can be changed on the command line (`--bfo-nc 50 --abc-limit 0.1`).

### One honest caveat: single 2-D rounds can go either way

`python arena_stats_2d.py` plays the arena setting for 30 seeds per function (results in `arena_2d_summary.md`):

| Function | ABC won | BFO won | median final error BFO | median final error ABC |
|---|---|---|---|---|
| Sphere | 30 | 0 | 1.18e-02 | 9.15e-16 |
| Rosenbrock | 12 | **18** | 3.59e-02 | 7.31e-02 |
| Rastrigin | 30 | 0 | 2.13e-01 | 1.80e-09 |
| Ackley | 30 | 0 | 1.28e-01 | 2.29e-07 |
| Griewank | 30 | 0 | 4.41e-02 | 4.34e-03 |
| Schwefel | 30 | 0 | 6.77e-02 | 1.99e-05 |

ABC wins every round on five of the six functions. **On Rosenbrock in 2-D, BFO actually wins more often** (18 of 30
rounds; the difference is only just significant, p = 0.048). So if a round on Rosenbrock shows BFO ahead, that is
a genuine result, not a bug. It does not contradict the report: at D = 10, 30 and 50 ABC is significantly better on
Rosenbrock too. A possible reason (a hypothesis, not tested here) is that ABC changes one coordinate per trial,
which is awkward in a narrow curved valley in only two dimensions, whereas a BFO tumble moves all coordinates at
once. Use this as an example of why the report relies on 30 runs and a statistical test instead of one animation.

---

## 3. What is in the folder

| File | Purpose |
|---|---|
| `foraging_arena.py` | **The animated simulation** (pygame): bacteria, bees, flowers, hive, live chart, score |
| `foraging_engine.py` | BFO and ABC as step-wise engines (one event per evaluation) that drive the arena |
| `arena_art.py` | Drawing code for the bacteria, bees, flowers, hive and the two backgrounds |
| `verify_engine.py` | Proves the engines give exactly the same results as the experiment code |
| `arena_stats_2d.py`, `arena_2d_summary.md` | Win rates of the arena setting over 30 seeds |
| `bfo_vs_abc.py` | The two algorithms (batch form), the benchmark functions, and the experiments |
| `make_report.py` | Turns the saved results into tables and figures |
| `results_summary.md` | **All tables** (setup, statistics, success rates, scalability, sensitivity, supplementary check) |
| `results_per_run.csv` | Raw final error of every single run (for your own analysis or appendix) |
| `figures/` | `fig1_convergence`, `fig2_final_error_boxplots`, `fig3_scalability`, `fig4_sensitivity` |
| `examples/` | Arena videos (`arena_Rastrigin.mp4`, `arena_Ackley.mp4`) and screenshots, plus `older_2d_demo/` |
| `results/` | Saved raw results (`*.pkl`), the tuned parameters (`best_params.json`) and the run log |
| `demo_2d.py` | Older matplotlib 2-D animation (superseded by the arena) |

---

## 4. Method

**Fairness rules**
- Identical budget for both algorithms: 2000 x D function evaluations (60,000 at D = 30). Runs are stopped by an
  evaluation counter, not by an iteration count.
- Both use 30 individuals (30 bacteria / 30 food sources = 60 bees) and, for the same run number, start from the
  same random initial population.
- Each algorithm has exactly one tuned parameter, chosen on separate pilot runs (10 per setting, different seeds
  from the main experiment) by best mean rank across the six functions.
- 30 independent runs per algorithm, function and dimension. Statistical test: two-sided Wilcoxon rank-sum at 5 %.

**Algorithms**
- **BFO** (Passino, 2002): chemotaxis (tumble + up to 4 swim steps), reproduction (healthiest half splits),
  elimination-dispersal (probability 0.25). Nc = 50, Ns = 4, Nre = 4. Step size C = 0.01 x search range (tuned).
- **ABC** (Karaboga, 2005): employed bees, onlooker bees (roulette-wheel selection), scout bee. SN = 30,
  abandonment limit = 0.1 x SN x D (tuned; see note 2 below).

**Benchmarks** (global minimum 0): Sphere, Rosenbrock (unimodal); Rastrigin, Ackley, Griewank, Schwefel
(multimodal). The optimum of every function except Schwefel is moved away from the centre of the search space by a
fixed random shift, so neither algorithm benefits from a centre bias.

---

## 5. Main result (D = 30, 30 runs, mean final error)

| Function | BFO | ABC | Runs reaching error <= 0.01 (BFO / ABC) |
|---|---|---|---|
| Sphere | 2.15e+02 | 1.03e-11 | 0 / 30 |
| Rosenbrock | 9.36e+03 | 2.12 | 0 / 0 |
| Rastrigin | 2.11e+02 | 0.329 | 0 / 18 |
| Ackley | 18.5 | 1.83e-05 | 0 / 30 |
| Griewank | 3.07 | 5.70e-04 | 0 / 29 |
| Schwefel | 4.89e+03 | 366 | 0 / 0 |

Full tables (standard deviation, best, worst, p-values, CPU time, D = 10 / 50, sensitivity) are in
`results_summary.md`.

---

## 6. Notes you should mention when presenting

1. **BFO is the canonical algorithm**, with a constant step size and a tumble step that is always taken, even when
   it makes things worse. This limits its final precision. To check that the conclusion does not depend on this,
   a supplementary BFO variant with a linearly decaying step was also run (Table 6 in `results_summary.md`):
   it improved BFO by about 1.1 to 2.3 times depending on the function, but ABC still won by orders of magnitude.
2. **ABC's `limit` parameter had no real effect at this budget.** The scout phase almost never fired in
   60,000 evaluations, so all four settings gave practically identical results (see the scout-event table in
   `results_summary.md`, section 5). The value 0.1 was kept only because it won a near-tied comparison.
3. BFO's cell-to-cell swarming term is left out: with Passino's default coefficients it is numerically zero at
   these search-space scales.
4. The arena is an illustration in D = 2 with reduced Nc and a smaller ABC limit (section 2). The conclusions come
   from the 30-run statistics in the tables and figures, not from one animation. On 2-D Rosenbrock BFO can win.
5. CPU times are Python/NumPy process times. Both algorithms do the same number of evaluations, so the times are
   similar and are not a performance argument.

## 7. Suggested order for a live demonstration

1. `python foraging_arena.py` - let one round play (about 40 s). Point out tumble/swim, splitting and dying
   bacteria on the left, employed / onlooker / scout bees on the right, and the convergence chart.
2. Press **N** a few times, or **A**, to show the score accumulating; press **4** (Ackley) or **6** (Schwefel).
3. Say that this is D = 2 and one round is not evidence. Open `figures/fig1_convergence.png` and
   `fig2_final_error_boxplots.png` - the 30-run statistics.
4. Open `results_summary.md` - p-values and success rates.
5. If asked about fairness or tuning, show `fig4_sensitivity.png` and `fig3_scalability.png`; if asked about
   whether the animation is real, run `python verify_engine.py`.

## 8. Troubleshooting

- **`pip install` fails for pygame-ce**: use a current Python 3 release (the arena was tested with Python 3.13 and
  pygame-ce 2.5.8). If you already have the classic `pygame` installed, run `pip uninstall pygame` first;
  `pygame` and `pygame-ce` cannot be installed side by side.
- **No window opens on a remote / SSH session**: the arena needs a screen. Use `--headless --record arena.mp4`
  there and play the video on your own computer.
- **Window is too big for the screen**: it is resizable; drag the corner. It starts scaled to fit your desktop.
- **Animation looks jerky**: the arena is capped at 60 frames per second; on the test machine a frame took about
  7 ms to draw without a display. If yours is slower, make the window smaller (drag a corner) and close other
  programs. UP / DOWN changes how many evaluations per second are simulated, not how fast frames are drawn.
- **MP4 recording says ffmpeg is missing**: install ffmpeg, or record a GIF with `--record arena.gif` instead
  (larger file, lower quality).

## References
- K. M. Passino, "Biomimicry of bacterial foraging for distributed optimization and control," *IEEE Control Systems Magazine*, 2002.
- D. Karaboga, "An idea based on honey bee swarm for numerical optimization," Technical Report TR06, Erciyes University, 2005.
