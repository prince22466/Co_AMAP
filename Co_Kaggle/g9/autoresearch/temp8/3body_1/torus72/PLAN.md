# Fixed n72 pilot

Board bae430860954e31d696763edc1b53dc8bcf0f99d. No imported poses.
PREREG: target 8.980, baseline side 9; q=9..4 optimal/minimal
internal seam count matching (one for q≥5, two for q=4); allowed k from
1..4, 1..6, 1..4, 1..2, 0..1, 1..2 respectively. Positions by column i
and ascending rank j are (ic, ((i+k) mod q)s+j/c), c²+s²=1,
sc=1/q, c>s>0. Recenter tight box. Every actual opened guide must pass
all three v20 reads using center factor 1+3e−8 before numerical work.
Treat k at q9 as the seed. Then maximize versus minimize the symmetric
difference between old and new internal seam-column sets. Ties use
(k−seed) mod q then integer k. One shared q9 stage per seed.

At each stage: use guide plus .75 times prior free state minus prior
guide (q9 uses guide only), clip to each center coordinate ±4.49 and
unwrapped bearing θq±π/4. Use best objective in 120 L-BFGS-B calls
including line search on unit-weight squared positive SAT pair and wall
violations plus .002 Σ‖p−p_ref‖² + .02 Σ(θ−θq)², then 240 calls
without anchoring. All true squares, free 216 variables; no retained
plane, no forced shape. Evaluate numeric physical gaps for every state.
If minimum pair gap at least −1e−10 check all three v20 after guard.
This is search, not a feasible-motion claim. One thread, 75 process CPU
seconds total, 44 stages, no repeats.

Separate immediate actual legal 72 at ≤8.980 via all three parses from
a numerical gate: at q4 worst and second worst among 2556 unordered
pair and 288 wall violations ≤.001 and ≤.00075 AND all seven original
full longitudinal rails have at least one adjacent pair failing both
original positive longitudinal projection tests at current bearings
by ≥.01 and clearing a transverse axis to within .001. Map bearings to
nearest q9 longitudinal axis mod π/2 (tie downward). Only on numerical
gate, take best passing seed (worst, second, seed lexicographic) from each
arm plus its matched partner: ≤2 paired finishes using one fixed-bearing
center LP, then ≤12 free-angle trust steps, with guarded output rescored.
No finish if gate fails. No other counts or imported poses.
