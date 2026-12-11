# BFO vs ABC - simulation results

## 1. Experimental setup

- Budget: 2000 x D function evaluations per run (60,000 at D = 30), identical for both algorithms.
- Population: 30 bacteria (BFO) / 30 food sources = 60 bees (ABC); same random initial population per run number.
- BFO (Passino 2002): Nc = 50, Ns = 4, Nre = 4, Ped = 0.25, step C = 0.01 x (ub - lb) (tuned).
- ABC (Karaboga 2005): SN = 30, limit = 0.1 x SN x D (tuned), roulette-wheel onlookers.
- Tuning: 10 pilot runs per setting with seeds different from the main experiment; setting with the best mean rank across the six functions was kept.
- Main experiment: 30 independent runs per algorithm and function at D = 30. Scalability: D = 10, 30, 50 with 30 runs each.
- Success = best error <= 0.01. All functions have a global minimum of 0, so final error = best objective value found.

| Function | Type | Search range | Optimum moved from centre? |
|---|---|---|---|
| Sphere | unimodal | [-100, 100] | yes (random shift) |
| Rosenbrock | unimodal | [-30, 30] | yes (random shift) |
| Rastrigin | multimodal | [-5.12, 5.12] | yes (random shift) |
| Ackley | multimodal | [-32, 32] | yes (random shift) |
| Griewank | multimodal | [-600, 600] | yes (random shift) |
| Schwefel | multimodal | [-500, 500] | no (optimum at 420.97 per dimension) |

## 2. Main result, D = 30, 30 runs, final error

| Function | Algorithm | Mean | Std | Best | Worst | p-value (rank-sum) | Better algorithm |
|---|---|---|---|---|---|---|---|
| Sphere | BFO | 2.15e+02 | 3.61e+01 | 1.39e+02 | 2.63e+02 |  |  |
|  | ABC | 1.03e-11 | 8.23e-12 | 5.91e-13 | 3.25e-11 | <1e-10 | ABC |
| Rosenbrock | BFO | 9.36e+03 | 3.66e+03 | 3.97e+03 | 1.99e+04 |  |  |
|  | ABC | 2.12e+00 | 2.32e+00 | 5.84e-02 | 1.29e+01 | <1e-10 | ABC |
| Rastrigin | BFO | 2.11e+02 | 1.66e+01 | 1.83e+02 | 2.44e+02 |  |  |
|  | ABC | 3.29e-01 | 5.17e-01 | 6.98e-09 | 1.68e+00 | <1e-10 | ABC |
| Ackley | BFO | 1.85e+01 | 5.50e-01 | 1.72e+01 | 1.94e+01 |  |  |
|  | ABC | 1.83e-05 | 9.43e-06 | 6.26e-06 | 4.47e-05 | <1e-10 | ABC |
| Griewank | BFO | 3.07e+00 | 3.51e-01 | 2.33e+00 | 3.60e+00 |  |  |
|  | ABC | 5.70e-04 | 2.27e-03 | 6.60e-11 | 1.12e-02 | <1e-10 | ABC |
| Schwefel | BFO | 4.89e+03 | 4.66e+02 | 4.32e+03 | 6.06e+03 |  |  |
|  | ABC | 3.66e+02 | 1.38e+02 | 2.06e-01 | 5.92e+02 | <1e-10 | ABC |

Two-sided Wilcoxon rank-sum (Mann-Whitney U) test at 5 %: ABC is significantly better on 6 of 6 functions.
Probability that a random ABC run beats a random BFO run: Sphere 1.00, Rosenbrock 1.00, Rastrigin 1.00, Ackley 1.00, Griewank 1.00, Schwefel 1.00.

## 3. Reliability, speed and cost, D = 30

| Function | BFO success | ABC success | BFO mean FEs to target | ABC mean FEs to target | BFO CPU s/run | ABC CPU s/run |
|---|---|---|---|---|---|---|
| Sphere | 0/30 | 30/30 | - | 16,890 | 0.21 | 0.18 |
| Rosenbrock | 0/30 | 0/30 | - | - | 0.38 | 0.34 |
| Rastrigin | 0/30 | 18/30 | - | 52,807 | 0.36 | 0.31 |
| Ackley | 0/30 | 30/30 | - | 37,444 | 0.48 | 0.42 |
| Griewank | 0/30 | 29/30 | - | 31,691 | 0.43 | 0.40 |
| Schwefel | 0/30 | 0/30 | - | - | 0.34 | 0.31 |

CPU time is Python/NumPy process time on the machine that ran the simulation; both algorithms perform the same number of evaluations, so it mostly reflects bookkeeping overhead.

## 4. Scalability: mean (std) of final error, 30 runs

| Function | Algorithm | D = 10 | D = 30 | D = 50 |
|---|---|---|---|---|
| Sphere | BFO | 2.86e+01 (7.78e+00) | 2.15e+02 (3.61e+01) | 4.79e+02 (6.25e+01) |
|  | ABC | 1.79e-12 (2.80e-12) | 1.03e-11 (8.23e-12) | 5.39e-11 (4.05e-11) |
| Rosenbrock | BFO | 8.00e+02 (1.04e+03) | 9.36e+03 (3.66e+03) | 2.55e+04 (7.85e+03) |
|  | ABC | 3.01e+00 (2.94e+00) | 2.12e+00 (2.32e+00) | 2.39e+00 (2.10e+00) |
| Rastrigin | BFO | 4.15e+01 (6.31e+00) | 2.11e+02 (1.66e+01) | 4.16e+02 (3.24e+01) |
|  | ABC | 7.33e-06 (2.42e-05) | 3.29e-01 (5.17e-01) | 1.16e+00 (9.19e-01) |
| Ackley | BFO | 1.44e+01 (3.40e+00) | 1.85e+01 (5.50e-01) | 1.91e+01 (4.55e-01) |
|  | ABC | 5.79e-06 (3.84e-06) | 1.83e-05 (9.43e-06) | 3.94e-05 (1.88e-05) |
| Griewank | BFO | 1.23e+00 (8.06e-02) | 3.07e+00 (3.51e-01) | 5.23e+00 (4.15e-01) |
|  | ABC | 1.22e-02 (1.10e-02) | 5.70e-04 (2.27e-03) | 8.10e-08 (4.19e-07) |
| Schwefel | BFO | 1.16e+03 (2.28e+02) | 4.89e+03 (4.66e+02) | 9.07e+03 (5.18e+02) |
|  | ABC | 1.79e+01 (4.08e+01) | 3.66e+02 (1.38e+02) | 6.68e+02 (2.20e+02) |

Functions (out of 6) on which ABC is significantly better (rank-sum, 5 %): D = 10: 6, D = 30: 6, D = 50: 6.

## 5. Parameter sensitivity (D = 30, 10 pilot runs per setting, mean final error)

**BFO** - step size C / (ub - lb)

| Setting | Sphere | Rosenbrock | Rastrigin | Ackley | Griewank | Schwefel |
|---|---|---|---|---|---|---|
| 0.0001 | 6.63e+04 | 2.23e+08 | 4.13e+02 | 1.91e+01 | 6.05e+02 | 9.61e+03 |
| 0.001 | 4.90e+04 | 1.12e+08 | 2.10e+02 | 1.93e+01 | 4.31e+02 | 5.29e+03 |
| 0.005 | 3.22e+03 | 8.20e+05 | 2.18e+02 | 1.93e+01 | 2.26e+01 | 4.66e+03 |
| 0.01 (selected) | 2.06e+02 | 1.45e+04 | 2.20e+02 | 1.82e+01 | 3.02e+00 | 4.76e+03 |
| 0.05 | 4.20e+03 | 1.58e+06 | 2.76e+02 | 1.73e+01 | 3.95e+01 | 6.98e+03 |

**ABC** - limit / (SN x D)

| Setting | Sphere | Rosenbrock | Rastrigin | Ackley | Griewank | Schwefel |
|---|---|---|---|---|---|---|
| 0.1 (selected) | 1.15e-11 | 1.28e+00 | 2.03e-01 | 1.40e-05 | 2.52e-08 | 2.55e+02 |
| 0.5 | 1.15e-11 | 1.29e+00 | 2.03e-01 | 1.40e-05 | 2.52e-08 | 2.55e+02 |
| 1 | 1.15e-11 | 1.29e+00 | 2.03e-01 | 1.40e-05 | 2.52e-08 | 2.55e+02 |
| 2 | 1.15e-11 | 1.29e+00 | 2.03e-01 | 1.40e-05 | 2.52e-08 | 2.55e+02 |

**ABC scout events** - mean number of scout (abandonment) events per 60,000-evaluation run, replayed on the same 10 pilot seeds.

| limit / (SN x D) | Sphere | Rosenbrock | Rastrigin | Ackley | Griewank | Schwefel |
|---|---|---|---|---|---|---|
| 0.1 | 0.0 | 0.7 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

At this budget the abandonment limit is almost never reached, so ABC's results are practically independent of it; the value 0.1 was kept only because it won the (near-tied) mean-rank comparison.

## 6. Supplementary check: does a decaying BFO step close the gap? (D = 30, 30 runs)

Variant (not canonical BFO): step shrinks linearly to zero over the budget, initial step 0.05 x (ub - lb), chosen on pilot runs.

| Function | BFO (fixed step) | BFO (decaying step) | ABC | p-value, decaying BFO vs ABC |
|---|---|---|---|---|
| Sphere | 2.15e+02 | 1.10e+02 | 1.03e-11 | <1e-10 |
| Rosenbrock | 9.36e+03 | 4.02e+03 | 2.12e+00 | <1e-10 |
| Rastrigin | 2.11e+02 | 1.28e+02 | 3.29e-01 | <1e-10 |
| Ackley | 1.85e+01 | 1.70e+01 | 1.83e-05 | <1e-10 |
| Griewank | 3.07e+00 | 2.00e+00 | 5.70e-04 | <1e-10 |
| Schwefel | 4.89e+03 | 3.62e+03 | 3.66e+02 | <1e-10 |

## 7. Figures

- figures/fig1_convergence.png - median convergence curves with IQR band
- figures/fig2_final_error_boxplots.png - distribution of final errors
- figures/fig3_scalability.png - D = 10, 30, 50
- figures/fig4_sensitivity.png - sensitivity to step size (BFO) and limit (ABC)
