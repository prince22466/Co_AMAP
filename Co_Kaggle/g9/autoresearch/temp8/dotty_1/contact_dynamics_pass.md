# Temp 8: contact projection versus energy minimization

At the previously stress-tested headroom boxes (75 at 8.9573 and 318 at 17.9844), start each matched solver from the same spatially varying bearings: alternating quadrants, wedge-oriented sectors, or sinusoidal angles. The three projection variants project individually violated contacts and then enforce wall bounds, with fixed angles, free angles, or cyclic stochastic contact batches. The reference optimizes squared violation with L-BFGS. Each gets at most 1,600 iterations or sweeps, not an equal CPU budget.

| n | Best repair, free projections | Cyclic projections | L-BFGS |
|---:|---:|---:|---:|
| 75 | 9.01238845 | 9.00989160 | 9.00385964 |
| 318 | 18.00383795 | 18.00471965 | 18.00164050 |

L-BFGS beat the final squared residual of each projection variant on all ten matched starts. The 10 fixed-angle projection runs offered no feasible fixed-axis repair; repairs in the other arms stayed above grid. A jittered five-tile mixed-bearing control verified 2.73999996 under pinned v20. **No candidate or local score change.** Do not scale this solver substitution for these starts; search effort should go into discrete contact-topology changes, not projection sweeps.

From g9:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.contact_dynamics submissions/submission_13.csv /tmp/temp8-dynamics
