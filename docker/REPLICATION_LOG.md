---
venue: ICRA
year: 2026
repo: tkkim-robot__safe_control
url: https://github.com/tkkim-robot/safe_control
commit: 2a2c4a7
paper: "Beyond Collision Cones: Dynamic Obstacle Avoidance for Nonholonomic Robots via Dynamic Parabolic Control Barrier Functions"
languages: Python
ros: none
upstream_docker: none
replication_files: "Dockerfile, .dockerignore, docker/run_demo.sh, docker/dpcbf_bench.py, docker/check_math.py, docker/figure6.py, docker/released_example.py, docker/summary.py, docker/patches/readme_gains.patch (optional, not applied)"
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: "synthetic (as in the paper); random scenes reconstructed from the paper's figures, because the authors' benchmark is not public"
demo: "equations against the code; Fig. 6 ring scene; the released example; Fig. 8 for DPCBF and C3BF with 300 trials per number of obstacles"
run_command: "docker build -t safe_control:demo . && docker run --rm safe_control:demo"
result: partial
result_detail: "Main claim holds on our reconstructed scenes (300 per density, same for both): DPCBF success 100/99.7/95.7/94.7/75.3 % with 1/10/30/50/100 obstacles, C3BF 98/86.7/54/26.7/4.7 % (paper 100/100/86.3/70.3/32.3 and 100/79.7/39/16/0.7). Fig. 6 reproduced (goal at 7.0 s, paper 7.9 s; C3BF infeasible). Not reproduced: values within 10 points (DPCBF up to 43 points better), lower median QP cost, lead over MA-CBF-VO (own version equal to DPCBF). [demo] RESULT: FAIL (3 of 6 criteria)"
fixes: "none to upstream files; Gurobi replaced by Clarabel (HiGHS and OSQP as check and fallback) from outside; benchmark, scenes, obstacle walls, sensing range and two baselines written by us; gains 0.6 and 1.5 from issue 40 instead of the defaults"
image_size: 907 MB
build_minutes: 2
work_minutes: 85
date: "2026-12-23"
---

## Summary

Partial. The paper proposes a barrier function for a bicycle robot among moving obstacles (DPCBF) and claims that it
fails less often than the collision-cone barrier (C3BF), above all in dense scenes. That main claim holds here:

| Obstacles | DPCBF success, paper | here | C3BF success, paper | here |
|---|---|---|---|---|
| 1 | 100 % | 100 % | 100 % | 98.0 % |
| 10 | 100 % | 99.7 % | 79.7 % | 86.7 % |
| 30 | 86.3 % | 95.7 % | 39.0 % | 54.0 % |
| 50 | 70.3 % | 94.7 % | 16.0 % | 26.7 % |
| 100 | 32.3 % | 75.3 % | 0.7 % | 4.7 % |

300 trials per number, the same scenes for both methods. From 10 obstacles on, the paired difference has p < 1e-11.

What does not agree:

- **The numbers.** DPCBF does better than in the paper with 50 and 100 obstacles (+24 and +43 points). The authors'
  random scenes and benchmark script are not public, so our scenes are a reconstruction. That may be the reason;
  we could not confirm it.
- **The QP cost.** The paper reports a lower median for DPCBF. Here the median over successful runs is lower for C3BF
  up to 50 obstacles. The mean is lower for DPCBF, as in the paper.
- **The lead over MA-CBF-VO.** This baseline and the dynamic zone are not in the repository. We wrote them from their
  papers, so they are indications only. Our MA-CBF-VO succeeds as often as DPCBF; in the paper it fails far more often.

## Repository

- A library behind several papers. The README names this one for `dynamic_env/`; its BibTeX entry is the ICRA 2026 paper.
  The other papers cited there (CDC 2025, backup-based filters) use other folders and were not replicated.
- `dynamic_env/` has the two barriers, a tracking loop with moving obstacles, and one fixed example with 8 obstacles.
  There is no script for Fig. 6, 8 or 9 on any branch. In issue 26 the authors say that the random runs (seed 42) were
  not released; in issue 40, that the benchmark is in a private repository.
- The QP solver is Gurobi, fixed in `position_control/cbf_qp.py` (line 194). We did not use it. Its pip package comes with a
  trial licence for problems of limited size, which may be enough for these small QPs; we did not try it.

### Which commit fits the paper

| Date | Commit | What changed for this paper |
|---|---|---|
| 2025-09-13 | 14ac06f | last barrier before arXiv v1 (1 October 2025) apart from new gains and names |
| 2025-09-23 | 7ad2046 | `dynamic_env/` created; the radius-dependent factor is lost in the gradient |
| 2026-04-16 | 609c6bc | collision test repaired (issue 40); before, collisions with moving obstacles were not detected |
| 2026-07-13 | 27d8569 | gradient repaired; motion of the obstacle added to the CBF condition |
| 2026-10-07 | 2a2c4a7 | HEAD, used here |

No public commit is the code of the paper. We used HEAD for the verdict and ran the barrier of 14ac06f as a variant.

### Gains

| Source | k_lambda | k_mu |
|---|---|---|
| Appendix F of the paper | 0.144 | 0.505 |
| Default in the code (`dynamic_env/kinematic_bicycle2D_dpcbf.py`, line 16) | 0.1 | 0.5 |
| Used for the paper, according to the authors (issue 40) | 0.6 | 1.5 |

The code multiplies the last two by sqrt(s² - 1) / (s (r_obs + r_robot)); the paper does not mention this factor. We
used 0.6 and 1.5. They can be set with `k_lambda` and `k_mu` in `robot_spec`; the parabola drawn by `dynamic_env/robot.py`
(line 195) keeps 0.1 and 0.5. The authors also confirm alpha = 1.5, dt = 0.05 s and the nominal controller of the repository.

### Claims of the paper

Read from arXiv 2510.01402v2 (9 March 2026), as text and as page images.

| Claim | Paper | Here |
|---|---|---|
| Fig. 6: C3BF infeasible, DPCBF reaches the goal | at 7.9 s | yes, at 7.00 s |
| Fig. 8: success rates, DPCBF and C3BF | table above | order confirmed, values not |
| Fig. 8: DPCBF 100 % with 1 and with 10 obstacles | 300 of 300 each | 300 and 299 of 300 |
| Fig. 8: C3BF and MA-CBF-VO 100 % with 1 obstacle | 100 % | C3BF 98.0 %, own MA-CBF-VO 100 % |
| Fig. 8: dynamic zone with 1 and with 100 obstacles | 98.3 %, 0 % | own version 98.0 %, 0 % |
| Fig. 9: DPCBF has the lower median and mean QP cost than C3BF | yes | mean yes, median no |
| Theorem 1: valid barrier for one obstacle under input limits | proof | not checked; no failure in 300 single-obstacle runs |

## Steps

1. **Scenes read from the figures.** Fig. 6 and 7 are vector graphics, so positions, radii and velocity arrows can be
   read exactly.
   - *Fig. 6:* ten obstacles of radius 0.7 m on a circle of 5.5 m around (11, 7.5), moving to the centre. The start is
     (9, 7.5) with 0.5 m/s, the goal (20, 7.5). The arrows are twice as long as displacement / printed time. We took
     the displacement, and ran the arrows as a variant.
   - *Fig. 7 (100 obstacles):* we followed the obstacles back in time. They start at x between about 8 and 45 m. Most
     vertical positions only fit if they bounce between y = 0 and y = 30 m, as in an early version of the code (8c93e96).
     Velocity components reach 0.79 m/s. Obstacles overlap at the start. Start (3, 15), goal (50, 15).
   - The printed times of Fig. 7 do not fit constant obstacle speeds: "46 s" should be about 57 s.
2. **Pass criterion.** Written before the first simulation and not changed:
   - Scenes: x uniform in [8, 45], y in [0, 30], radius in [0.1, r_max] with r_max 0.3, 0.5 and 0.7 (100 trials each),
     both velocity components in [-0.8, 0.8], bounce in y only. Start speed 1 m/s (`main.py`). All obstacles within 15 m
     are constraints. Limit 100 s.
   - Table I for the robot: radius 0.3 m, a_max 5, beta_max 0.28, speed 0.2 to 3.5 m/s.
   - C1: barriers equal eq. (15) and (9); gradients and h_dot agree with finite differences (1e-4).
   - C2: in the Fig. 6 scene C3BF is infeasible at the first step and DPCBF arrives in 7.9 s ± 20 %.
   - C3, C4: success rate of DPCBF, of C3BF, within 10 points of Fig. 8 for all five numbers.
   - C5: with 10 to 100 obstacles DPCBF has more successes (paired McNemar p < 0.01) and fewer infeasible runs.
   - C6: with 10, 30 and 50 obstacles the median QP cost of successful runs is lower for DPCBF.
3. **Build.** No problems. Gurobi and do-mpc are left out.
4. **Solver.** `DirectQP` passes the matrices of the authors' `CBFQP` class to Clarabel.
5. **First run, discarded.** DPCBF failed in 35 of 300 runs with 10 obstacles, often with nothing near. In 34 of them
   Clarabel had stopped at its iteration limit on a feasible problem, and our code counted that as infeasible. The fault
   was ours. Now rows are normalised, a linear program (HiGHS) confirms every infeasible verdict, and OSQP solves the
   rest. On 8347 QPs taken from the runs, all verdicts equal those of an exhaustive search. The criterion stayed the same.
6. **Second run**, reported here (repeated once from the final image with identical rates), plus ten other configurations (not part of the criterion).
7. Two variants were added later: "C3BF with buffer" after the first run, when we saw how small the overlaps in its
   collisions are, and "MA-CBF-VO, alpha 1.5" after the second.

Containers had 3 CPUs, no GPU, one at a time (short checks ran beside the long run). The build compiles nothing, so
there were no parallel build jobs. The computer was shared; no computation time is reported.

## Result

Main run (`[demo]` output, HEAD):

```
[math] C1 PASS
  dpcbf          displacement speed  success    t =  7.00 s, QP cost  503.639, clearance  0.096 m
  dpcbf          arrow speed         infeasible t =  2.80 s, QP cost  416.747, clearance  1.426 m
  c3bf           displacement speed  infeasible t =  0.05 s, QP cost    0.000, clearance    inf m
  c3bf           arrow speed         infeasible t =  0.05 s, QP cost    0.000, clearance    inf m
[fig6] C2 PASS (paper: DPCBF at the goal at 7.9 s, C3BF infeasible)
[example] dynamic_env/main.py: goal reached at t = 12.25 s, robot at [19.98, 7.33]
[bench] C3 FAIL dpcbf success minus paper: N=1: +0.0, N=10: -0.3, N=30: +9.4, N=50: +24.4, N=100: +43.0
[bench] C4 FAIL c3bf success minus paper: N=1: -2.0, N=10: +7.0, N=30: +15.0, N=50: +10.7, N=100: +4.0
[bench] C5 PASS DPCBF more successes and fewer infeasible runs than C3BF, N = 10, 30, 50, 100
[bench] C6 FAIL median QP cost of successes, DPCBF / C3BF: N=10: 0.501 / 3.23e-10, N=30: 5.78 / 1.33, N=50: 51.7 / 11.8
[bench] all: FAIL
[demo] 3 of 6 criteria pass
[demo] RESULT: FAIL
```

### Rates

Success with 95 % Wilson interval; infeasible and collision in percent. 300 trials per row.

| Method | N | Success | Paper | Infeasible | Paper | Collision | Paper | Timeout | QP cost, median / mean |
|---|---|---|---|---|---|---|---|---|---|
| DPCBF | 1 | 100.0 [98.7, 100.0] | 100 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 0 / 0.087 |
| DPCBF | 10 | 99.7 [98.1, 99.9] | 100 | 0.3 | 0 | 0.0 | 0.0 | 0.0 | 0.5 / 7.7 |
| DPCBF | 30 | 95.7 [92.7, 97.5] | 86.3 | 3.3 | 9.3 | 0.7 | 4.4 | 0.3 | 5.8 / 40 |
| DPCBF | 50 | 94.7 [91.5, 96.7] | 70.3 | 3.3 | 19.3 | 1.3 | 10.4 | 0.7 | 52 / 117 |
| DPCBF | 100 | 75.3 [70.2, 79.9] | 32.3 | 22.0 | 51.3 | 2.7 | 16.4 | 0.0 | 285 / 361 |
| C3BF | 1 | 98.0 [95.7, 99.1] | 100 | 0.0 | 0 | 2.0 | 0.0 | 0.0 | 0 / 0.2 |
| C3BF | 10 | 86.7 [82.4, 90.1] | 79.7 | 2.7 | 8 | 10.3 | 12.3 | 0.0 | 0 / 13 |
| C3BF | 30 | 54.0 [48.3, 59.6] | 39 | 20.0 | 36.7 | 26.0 | 24.3 | 0.0 | 1.3 / 145 |
| C3BF | 50 | 26.7 [22.0, 31.9] | 16 | 37.7 | 64 | 35.7 | 20.0 | 0.0 | 12 / 172 |
| C3BF | 100 | 4.7 [2.8, 7.7] | 0.7 | 75.3 | 92.3 | 20.0 | 7.0 | 0.0 | 426 / 1068 |
| DPCBF, Sept. 2025 | 1 | 100.0 [98.7, 100.0] |  | 0.0 |  | 0.0 |  | 0.0 | 0 / 0.089 |
| DPCBF, Sept. 2025 | 10 | 98.3 [96.2, 99.3] |  | 0.7 |  | 1.0 |  | 0.0 | 0.57 / 3.4 |
| DPCBF, Sept. 2025 | 30 | 93.7 [90.3, 95.9] |  | 0.0 |  | 6.0 |  | 0.3 | 4.3 / 26 |
| DPCBF, Sept. 2025 | 50 | 84.0 [79.4, 87.7] |  | 4.0 |  | 12.0 |  | 0.0 | 25 / 67 |
| DPCBF, Sept. 2025 | 100 | 59.7 [54.0, 65.1] |  | 8.0 |  | 32.3 |  | 0.0 | 143 / 198 |
| C3BF, Sept. 2025 | 1 | 97.7 [95.3, 98.9] |  | 0.0 |  | 2.3 |  | 0.0 | 0 / 0.16 |
| C3BF, Sept. 2025 | 10 | 85.3 [80.9, 88.9] |  | 5.0 |  | 9.7 |  | 0.0 | 0.00012 / 7.5 |
| C3BF, Sept. 2025 | 30 | 49.0 [43.4, 54.6] |  | 35.7 |  | 15.0 |  | 0.3 | 1.8 / 168 |
| C3BF, Sept. 2025 | 50 | 27.3 [22.6, 32.6] |  | 53.3 |  | 19.3 |  | 0.0 | 31 / 340 |
| C3BF, Sept. 2025 | 100 | 6.3 [4.1, 9.7] |  | 82.7 |  | 11.0 |  | 0.0 | 426 / 829 |
| C3BF with buffer | 1 | 99.7 [98.1, 99.9] |  | 0.0 |  | 0.3 |  | 0.0 | 0 / 0.27 |
| C3BF with buffer | 10 | 95.0 [91.9, 96.9] |  | 3.7 |  | 1.3 |  | 0.0 | 0.00075 / 18 |
| C3BF with buffer | 30 | 70.0 [64.6, 74.9] |  | 22.3 |  | 6.7 |  | 1.0 | 5.4 / 137 |
| C3BF with buffer | 50 | 42.3 [36.9, 48.0] |  | 45.3 |  | 11.3 |  | 1.0 | 39 / 315 |
| C3BF with buffer | 100 | 5.7 [3.6, 8.9] |  | 84.3 |  | 8.3 |  | 1.7 | 806 / 1181 |
| DPCBF, 10 nearest | 1 | 100.0 [98.7, 100.0] |  | 0.0 |  | 0.0 |  | 0.0 | 0 / 0.087 |
| DPCBF, 10 nearest | 10 | 99.7 [98.1, 99.9] |  | 0.3 |  | 0.0 |  | 0.0 | 0.5 / 7.7 |
| DPCBF, 10 nearest | 30 | 95.7 [92.7, 97.5] |  | 3.3 |  | 0.7 |  | 0.3 | 5.8 / 40 |
| DPCBF, 10 nearest | 50 | 94.3 [91.1, 96.4] |  | 3.7 |  | 1.0 |  | 1.0 | 51 / 110 |
| DPCBF, 10 nearest | 100 | 75.7 [70.5, 80.2] |  | 20.7 |  | 2.7 |  | 1.0 | 253 / 333 |
| C3BF, 10 nearest | 1 | 98.0 [95.7, 99.1] |  | 0.0 |  | 2.0 |  | 0.0 | 0 / 0.2 |
| C3BF, 10 nearest | 10 | 86.7 [82.4, 90.1] |  | 2.7 |  | 10.3 |  | 0.0 | 0 / 13 |
| C3BF, 10 nearest | 30 | 57.3 [51.7, 62.8] |  | 15.0 |  | 27.7 |  | 0.0 | 1.7 / 138 |
| C3BF, 10 nearest | 50 | 39.3 [34.0, 45.0] |  | 24.3 |  | 36.3 |  | 0.0 | 24 / 207 |
| C3BF, 10 nearest | 100 | 11.0 [7.9, 15.0] |  | 50.7 |  | 38.3 |  | 0.0 | 80 / 249 |
| DPCBF, default gains | 1 | 100.0 [98.7, 100.0] |  | 0.0 |  | 0.0 |  | 0.0 | 0 / 1.1 |
| DPCBF, default gains | 10 | 98.7 [96.6, 99.5] |  | 1.0 |  | 0.3 |  | 0.0 | 23 / 126 |
| DPCBF, default gains | 30 | 79.3 [74.4, 83.5] |  | 17.0 |  | 2.0 |  | 1.7 | 531 / 677 |
| DPCBF, default gains | 50 | 56.7 [51.0, 62.2] |  | 39.0 |  | 2.0 |  | 2.3 | 985 / 1190 |
| DPCBF, default gains | 100 | 21.3 [17.1, 26.3] |  | 74.0 |  | 4.3 |  | 0.3 | 1820 / 2052 |
| DPCBF, printed gains | 1 | 100.0 [98.7, 100.0] |  | 0.0 |  | 0.0 |  | 0.0 | 0 / 0.22 |
| DPCBF, printed gains | 10 | 98.7 [96.6, 99.5] |  | 0.3 |  | 0.3 |  | 0.7 | 2.6 / 16 |
| DPCBF, printed gains | 30 | 93.0 [89.5, 95.4] |  | 6.0 |  | 0.3 |  | 0.7 | 54 / 133 |
| DPCBF, printed gains | 50 | 86.7 [82.4, 90.1] |  | 11.7 |  | 1.0 |  | 0.7 | 242 / 333 |
| DPCBF, printed gains | 100 | 55.7 [50.0, 61.2] |  | 40.0 |  | 3.0 |  | 1.3 | 756 / 803 |
| MA-CBF-VO (ours) | 1 | 100.0 [98.7, 100.0] | 100 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 0 / 0.026 |
| MA-CBF-VO (ours) | 10 | 100.0 [98.7, 100.0] | 78.3 | 0.0 | 8.3 | 0.0 | 13.4 | 0.0 | 0.0033 / 1.8 |
| MA-CBF-VO (ours) | 30 | 97.3 [94.8, 98.6] | 36.3 | 1.7 | 40.7 | 0.3 | 23.0 | 0.7 | 2.6 / 11 |
| MA-CBF-VO (ours) | 50 | 91.3 [87.6, 94.0] | 21.3 | 7.0 | 63 | 1.3 | 15.7 | 0.3 | 11 / 28 |
| MA-CBF-VO (ours) | 100 | 76.7 [71.6, 81.1] | 6.5 | 19.3 | 84 | 3.3 | 9.5 | 0.7 | 36 / 75 |
| MA-CBF-VO (ours), alpha 1.5 | 1 | 100.0 [98.7, 100.0] |  | 0.0 |  | 0.0 |  | 0.0 | 0 / 0.55 |
| MA-CBF-VO (ours), alpha 1.5 | 10 | 99.0 [97.1, 99.7] |  | 0.7 |  | 0.0 |  | 0.3 | 0.45 / 6.8 |
| MA-CBF-VO (ours), alpha 1.5 | 30 | 98.3 [96.2, 99.3] |  | 1.3 |  | 0.0 |  | 0.3 | 11 / 42 |
| MA-CBF-VO (ours), alpha 1.5 | 50 | 93.0 [89.5, 95.4] |  | 7.0 |  | 0.0 |  | 0.0 | 35 / 75 |
| MA-CBF-VO (ours), alpha 1.5 | 100 | 63.0 [57.4, 68.3] |  | 34.0 |  | 1.7 |  | 1.3 | 123 / 213 |
| Dynamic zone (ours) | 1 | 98.0 [95.7, 99.1] | 98.3 | 2.0 | 1.7 | 0.0 | 0.0 | 0.0 | 0 / 0.12 |
| Dynamic zone (ours) | 10 | 83.7 [79.1, 87.4] | 69.7 | 15.7 | 30.3 | 0.0 | 0.0 | 0.7 | 1.6 / 1.8 |
| Dynamic zone (ours) | 30 | 34.0 [28.9, 39.5] | 14.7 | 66.0 | 84.7 | 0.0 | 0.6 | 0.0 | 3.9 / 5.5 |
| Dynamic zone (ours) | 50 | 9.3 [6.5, 13.2] | 3 | 90.7 | 96.7 | 0.0 | 0.3 | 0.0 | 6.1 / 18 |
| Dynamic zone (ours) | 100 | 0.0 [0.0, 1.3] | 0 | 100.0 | 99.7 | 0.0 | 0.3 | 0.0 | - |

### What the variants show

- **Code at the time of the paper** ("Sept. 2025"). C3BF becomes infeasible nearly as often as in Fig. 8 (0, 5, 36, 53,
  83 % against 0, 8, 37, 64, 92 %). DPCBF is still better than in Fig. 8 with 50 and 100 obstacles, but it collides more
  often than HEAD (32 % against 3 % with 100 obstacles). The repairs of July 2026 clearly reduce collisions in these scenes.
- **Ten nearest obstacles** (the default of the repository) instead of all within 15 m: no visible change for DPCBF, fewer
  infeasible runs for C3BF.
- **C3BF with buffer.** DPCBF enlarges the radii by 5 %; the C3BF class does not. All 282 collisions of C3BF are overlaps of
  less than 35 mm; in one time step robot and obstacle can approach by up to 0.23 m. With
  the same 5 % buffer, C3BF collides far less (26 % to 7 % with 30 obstacles) and succeeds more often (54 % to 70 %). DPCBF stays ahead by 5 to 70 points from 10 obstacles on.
  Did the C3BF of the paper have a buffer? Table I lists a safety buffer s = 1.05 for the robot, but the text introduces s only
  for DPCBF (Assumption 2) and does not say if C3BF used it. In the code, `beta` is 1.0 by default
  (`dynamic_env/kinematic_bicycle2D_c3bf.py`, line 20) and no caller passes another value for the CBF-QP; only the drawing of the cone
  uses 1.05 (`dynamic_env/robot.py`, line 75).
- **Gains.** With the default gains of the code DPCBF succeeds in 21 % of the runs with 100 obstacles, with the gains
  printed in the paper in 56 %, with those of issue 40 in 75 %. In the Fig. 6 scene the default gains fail (infeasible at 4.25 s).
- **MA-CBF-VO, our version.** With the values of its own paper (alpha = 10) it succeeds as often as DPCBF: 97, 91 and 77 %
  with 30, 50 and 100 obstacles, no significant paired difference (p > 0.1). With alpha = 1.5, as DPCBF has, it reaches 98, 93 and
  63 %. The paper gives 36, 21 and 6.5 %. So the lead over this method is not confirmed, but nor is it refuted: the authors' version and
  its settings are unknown.
- **Dynamic zone, our version.** Same trend as in the paper, somewhat better: 98, 84, 34, 9 and 0 % success (98.3,
  69.7, 14.7, 3 and 0 %). The
  sharpness of its softplus (10) is our choice.

### Code against equations

Median and largest relative error over 2000 random states:

| Check | Median | Largest |
|---|---|---|
| DPCBF value at HEAD, smoothing off, against eq. (15) with the radius factor | 1e-10 | 1e-9 |
| DPCBF value at HEAD, default smoothing (eps_d 0.1 m, eps_v 0.05 m/s) | 1.3 % | 12 % |
| DPCBF gradient at HEAD against finite differences | 3e-10 | 2e-9 |
| C3BF value and gradient against eq. (9) | 2e-7 | 4e-6 |
| h_dot at HEAD, obstacle motion included | 1e-10 | 3e-9 |
| h_dot as in eq. (3) and (22) of the paper, obstacle motion left out | 7 % | 157 % |
| DPCBF gradient of 14ac06f | 88 % | 507 % |

- Eq. (22) has only the motion of the robot, so it is exact for a static obstacle. For a moving obstacle, h_dot also needs the term dh/dp_obs · v_obs. HEAD has
  it (27d8569); the paper and the code of that time do not.
- In 14ac06f the last term of dh/dv has the wrong sign. The paper has it right (eq. 18), and so has HEAD.

### Collision test

- Robot and obstacles are discs; the test compares centre distances at the time steps, without buffer. This is the
  "body intersects" of the paper for a disc of 0.3 m.
- We also computed the smallest distance between two steps. No successful DPCBF run touches an obstacle there. For C3BF,
  20 of 260 successes with 10 obstacles and 54 of 162 with 30 do.
- The solver status decides about "infeasible"; the first event ends the trial, as in the paper.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/tkkim-robot__safe_control.git
cd tkkim-robot__safe_control
docker build -t safe_control:demo .
docker run --rm safe_control:demo quick                       # about 1 minute, no verdict
docker run --rm safe_control:demo                             # about 8 minutes with 3 CPUs
mkdir -p out && chmod 777 out
docker run --rm -v "$PWD/out:/out" -e OUT_DIR=/out safe_control:demo full     # about 40 minutes
```

## Limitations / notes

- The random scenes are ours. Size of the field, speeds and bouncing come from one figure with 100 obstacles; we used the
  same field for fewer obstacles. The start speed in the benchmark is not given.
- Is the QP cost in Fig. 9 taken over successful runs only? The paper does not say; we assumed so.
- One C3BF run with 10 obstacles ended because neither solver converged on a problem at the edge of feasibility. It counts
  as not successful.
- We could not reproduce the region of Fig. 13: with our reading of eq. (82), (89), (117) and (123) and Table I, the point
  (0.144, 0.505) lies outside both conditions. This may be a mistake in our reading and was not pursued.
- `dynamic_env/main.py` works after the editable install of the README. Issue 44 (`No module named 'safe_control'`) appears
  when that step is left out. It then needs Gurobi and a display; `docker/released_example.py` runs it without them,
  and the robot reaches the goal at 12.25 s.

## Reviewer note (2026-12-23)

- Result `partial` confirmed: the main comparison holds on scenes reconstructed by us, but most rates differ from Fig. 8 by more than our limit, and the authors' scenes are not public.
- All rates of DPCBF, C3BF, C3BF with buffer, the September 2025 version and MA-CBF-VO were counted again from the CSV files: identical. The 282 collisions of C3BF have overlaps of at most 34.9 mm. The criterion file is from 08:40, before the first simulation.
- Gradients checked with a separate finite-difference script (500 random states): at HEAD all four components agree within 1e-9. In 14ac06f the components for x, y and heading agree as well, and only the one for the speed is wrong (median 73 %); changing the sign of its last term brings it within 1e-9. HEAD already has this correction, so there is nothing to repair now.
- Gains 0.6 and 1.5: read in issue 40, where the authors give them for the reported experiments and confirm alpha, dt and the nominal controller.
- The discarded first run is described openly in the log; its cause was our solver substitute, not the authors' code. The criterion was not changed.
- MA-CBF-VO and the dynamic zone are our own versions. Their results must not be read as a statement about the paper's baselines.
