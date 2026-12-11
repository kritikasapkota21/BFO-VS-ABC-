# Arena setting (D = 2): how often each algorithm wins a round

Arena setting: D = 2, 4000 evaluations, BFO Nc = 10 / step = 0.01 x range, ABC limit = 0.3 x SN x D, 30 seeds per function

| Function | ABC won | BFO won | draw | median final error BFO | median final error ABC | rank-sum p |
|---|---|---|---|---|---|---|
| Sphere | 30 | 0 | 0 | 1.18e-02 | 9.15e-16 | 3.0e-11 |
| Rosenbrock | 12 | 18 | 0 | 3.59e-02 | 7.31e-02 | 4.8e-02 |
| Rastrigin | 30 | 0 | 0 | 2.13e-01 | 1.80e-09 | 3.0e-11 |
| Ackley | 30 | 0 | 0 | 1.28e-01 | 2.29e-07 | 3.0e-11 |
| Griewank | 30 | 0 | 0 | 4.41e-02 | 4.34e-03 | 3.8e-10 |
| Schwefel | 30 | 0 | 0 | 6.77e-02 | 1.99e-05 | 1.2e-10 |
| **all** | **162** | **18** | **0** | | | |

This is a 2-D illustration. The report's conclusions rest on the 30-run experiment at D = 10, 30 and 50 (`results_summary.md`), where ABC is significantly better on all six functions.
