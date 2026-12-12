# n338: couple two separated, load-bearing pair rotations

**No score gain.** Guided full-unit endpoint **18.8801880070390189**, phase-shuffled **18.8796187901368197**, S13 **18.8776153404457430**. All three pinned v20 routes accept the saved full-count geometry on both arms; both are worse than S13, by **0.00257266659** and **0.00200344969**, respectively.

### What the derivative does (and does not) predict

For a currently active face attached to tile A, write D,T for the displacement between centers projected onto its directed normal/tangent, and d for tile B's bearing relative to this normal. With centers held still, rotating A by α and B by β gives the *exact physical gap of that face*

    g(α,β) = D cos α + T sin α − 1/2 − h(d + β − α)
    h(x) = (|cos x| + |sin x|)/2.

On a smooth interval, choose β/α=(T+h′)/h′. This cancels the first-order term without individually null rotations. Require opposite speeds, clearance from every support cusp, positive second derivative −D + h(d)·(β/α−1)², plus an explicitly positive *finite* gain and mixed interaction in the real gap. Two distinct pairs/4 movers separated by >3.5 widths must both pass. This does **not** assume all other contacts remain feasible: they are allowed to lose clearance and are repaired using physical SAT branches. In contrast with a global tangent-nullspace/Hessian search, this deliberately trades specific other contacts for two target clearances.

- Scan 32 own positive-gap S13 groups. Among the eight strongest geometric candidates, build a linearized fixed-bearing compaction and retain pairs with nonzero contact dual weight. These weights describe the particular numerical LP basis, not universal structural necessity. n414 had the biggest geometric-only gain but just one loaded qualifying pair. n338 had the largest weaker-of-two dual-weighted finite gain (0.00030476), 4 candidate separated combinations and a reported scalar width gap of 0.00459554. No outside layout used.
- At the strongest n338 pair combination (#132/94 and #230/59, 5.8066 widths apart), each first-order sum cancels terms of **+0.00955947 and −0.00955947**. The mixed contributions to the finite angular differences were **+0.00059496/+0.00081023**; the actual per-face gains were **+0.00095022/+0.00105091**. This configuration creates **12 other overlaps** before relocation. The control permutes the same 4 signed angles among the **same 4 tiles** (same norm, absolute magnitudes and sign multiset), excluding numerical copies/reversals. To avoid a strawman, choose the nontrivial permutation best approximating simultaneous first-order cancellation. On this tape it exactly preserves the first pair and incurs −0.00381523 linear change on the second. Analytic slopes and quadratic coefficients are independently finite-difference checked.
- At the actual fixed bearings, allow all centers to move and up to 32 pairs in the two affected neighborhoods to choose alternative true SAT directions. All eight 2.8-second MILPs returned physically feasible solutions when the clock stopped; **none proved optimality**. Guided hard best 18.90563572, control 18.90639134. Matched three-stage all-angle fits with fading target-rotation penalty and true square LP verification give the final scores above. The target pairs both ended up contacting again on exactly their original owner-attached face (up to 1e−7) **on every guided and control endpoint**. The best guided layout had nine genuinely new contacts elsewhere; shuffled best had six (new: old gap >0.02 and final <1e−5). Local rotation clearance was real; it did not persist at the whole-packing level.
- **Planted mechanism check:** two independent nonparallel pairs must execute a common, prescribed translation towards their neighbors. At true square geometry, the guided spins permit +0.00032249, versus −0.00355534 for the norm-/multiset-matched shuffled assignment (it actually needs retreat) and +0.00000180 for no motion. All three pose files pass all three metric routes. This only tests the proposed docking maneuver, not best possible n4 box side.

### Replays

From the G9 scratch root, full search:

```sh
sh research_astra_solver/coupled/run.sh s13.csv research_astra_solver/coupled/replay local_replay gaps.csv
```

The wall-clock-bounded MILP is **not byte-deterministic across hosts/runs**; later angle refinements start from those incumbents. For independent verification of the **original saved bytes**, do not rerun the MILP:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=local_replay:seam:research_astra_solver:research_astra_solver/compact
python research_astra_solver/coupled/check.py s13.csv research_astra_solver/coupled
```

`check.py` rereads the source and retained hard/final CSVs, validates all 16 on three routes (plus three fixture CSVs), compares final SHA-256s, independently evaluates the gap derivatives and true contact diagnostics. Clean package: `README.md,run.sh,screen.py,dualrank.py,fit.py,post.py,check.py,inventory.json,selection.json,plan.json,arm_{0,1}.json,finish_{0,1}.json,checks.json,fixture_{guided,shuffled,unmoved}.csv,{hard,final}_{0,1}_{0..3}.csv`. Full optimization reuses `corner456/bevel.cpp` at zero bevel. No non-square bodies, external poses, uploads, or remote changes.
