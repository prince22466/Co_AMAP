# Paired orbital replacements with matched diversity and price controls

Start from Round 21's completed Core21-wide b6 design, R/B/C=20/31/15, with 1.617674312 Ha chemistry E2 and exact J8 1,174 T/pass. Do not warm-start geometry from new rows of the older atlases. At each group's frozen initial geometry, find the leading left singular vectors of the missing cross block (I−P)RP, where R is the molecular target minus the other groups and P is the projection onto that group's packed row span. Unpack each vector as a symmetric physical-orbital matrix. Propose its extreme eigenvectors truncated *before* rounding to native b6 at 2, 3, 4, 5, 7 and 10 physical components. Build the same deterministic pools for all arms.

In each arm, protect 29 of 31 rows by projected-channel pivots. Score both replacement rows *jointly* in the held-other-group residual using the 31-dimensional compressed PSD rank-15 gain. Explore distinct whole-row replacements and both sign gauges; preserve truly inactive angle words and use exact static price on each billed pair. Process the same 20 group visits with the same block solver. The novelty term optionally favors fitted group eigendirections outside the span of every other fitted group; its coefficient is 0.5. Where enabled, one inactive-word compiler pass reclaims headroom after a rejected group. Live or one-body words are not edited during reclamation.

| Arm | Matched E2 (Ha) | Assembled rank | Geometry replacements | Exact J8 T/pass before final completion |
|---|---:|---:|---:|---:|
| Frozen one-visit | 1.612409372 | 249 | 0 | 1174 |
| Gain only | 1.594238095 | 251 | 4 | 1251 |
| + Diversity | 1.594238095 | 251 | 4 | 1251 |
| Gain + in-loop recovery | 1.588081160 | 253 | 6 | 1239 |
| + Diversity and in-loop recovery | 1.588081160 | 253 | 6 | 1239 |
| Diversity + exact price + in-loop recovery | **1.586206368** | **257** | **10** | 1244 |
| Same price arm + missing-label reward | 1.594860629 | 253 | 6 | 1238 |

The bonus for diversity selected the same pairs as gain alone in the 18-pair searches; do not attribute gains to this bonus alone. The 30-pair price arm penalizes exact incremental positive T at 0.0004 Ha²/T. Its explicit support-bonus control adds twice the target mass from labels previously absent from every group and anchored against the receiving group's retained labels; it makes this fit worse, not better, under the same budget rules. The two density changes are not a change to the verifier, threshold, or physical target.

The new rows lowered the independent exact grouped-support floor from 1.34553 Ha to 1.28766 (initial gain) and 1.26111 (in-loop recovery). These are rejection floors for particular decoded geometries; none is a whole score or close to the 0.020 Ha E2 gate. Final inactive completion lowers the price arm 1244→1239 T/pass (Qangle128, scored Q381), unchanged 1.586206368 Ha. All ten circuits independently passed 81,920 dirty/pad/XOR/undo applications. 111.343M at hypothetical λ=52 is only a score scenario. The significant remaining constraint in these runs was encoded geometry: many positive later pair changes were rejected by exact static bill.

## Reproduce

Use the pinned FeMoCo source and R21 completed Core21-wide diagnostic from Round 21. Add the common quantized pursuit/R13 bills environment, the Round 16 native compiler, Round 19 witness, Round 20 coupling, and Round 21 controls directories to Python path. Single-thread OpenBLAS/OMP. The two-dimensional joint Ritz and projected-diversity tests are included.

    python diverse_cohort.py --test
    python diverse_cohort.py S14.npz R21.npz native --check
    python diverse_cohort.py S14.npz R21.npz recovery --check --witness-sweeps 4 --recoveries 4 --diversities 0 .5 --names recovery_gain recovery_diverse
    python diverse_cohort.py S14.npz R21.npz price --check --witness-sweeps 4 --recoveries 4 --diversities .5 --names price_only --coverage-weight 0 --cost-weight .0004 --max-billed-pairs 30
    python diverse_cohort.py S14.npz R21.npz coverage --check --witness-sweeps 4 --recoveries 4 --diversities .5 --names support_guard --coverage-weight 2 --cost-weight .0004 --max-billed-pairs 30
    python native_completion.py price/price_only.npz completed-price --js 8 --check

The exact support screen used in the control is Round 21's symbolic Givens support propagation, never thresholding decoded numerical angles. JSON files record input digests, frozen and candidate metrics, exact circuits, and which two slots changed; numerical checkpoints can be reproduced locally.

## Matched continuation and deliberately overbooked frontier

Starting with the one-visit frozen words and the completed price candidate, give each exactly five further forward PSD sweeps without changing any orbital words, using Round 18's exact refit utility. The price geometry reaches **1.552106373 Ha**, assembled rank **257**. The matched frozen control reaches **1.581353261 Ha**, rank 249, so the geometry gain after equal sweeps is **1.85%**. The unchanged molecular word kernel and independently emitted lookup both pass their diagnostic checks at the same **1,239 T/pass** and Qangle128. This is the best chemistry result here with an exact stock layout in the λ52 projected budget.

An alternative only overbooks the *search* raw cap by 55T. Conduct the same one-visit price search, allowing stock bills up to 1306T, and fail closed at reporting: the resulting 16 changed rows achieve 1.569141269 Ha in that matched single pass, rank 259, stock 1298T. Its exact word and dirty lookup checks pass, but **the stock bill is above** the λ52 projected cap. This arm is not a resource-qualified compact result and not claimed as a better endpoint than the paired 1.552106373 Ha arm. 

    python exact_refit.py S14.npz native/frozen.npz paired-frozen --sweeps 5
    python exact_refit.py S14.npz completed-price/diagnostic-j8.npz paired-new --sweeps 5
    python diverse_cohort.py S14.npz R21.npz overbook --check --witness-sweeps 4 --recoveries 4 --diversities .5 --names overbook --coverage-weight 0 --cost-weight .0004 --max-billed-pairs 30 --raw-t-slack 55
