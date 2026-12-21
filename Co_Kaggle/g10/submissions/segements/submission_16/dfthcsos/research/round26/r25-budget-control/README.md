# Same seven-bit .272287 Ha geometry with tighter normalization

This alternative keeps almost all of the pre-E1-normalization budget
on the same normalized FeMoCo archive. Use the source and solvers from
the one-body transfer audit. First do 24 orbital word passes at fixed
native offset, then eight cross-row pair passes, and only then allow
short alternations with a tight provisional normalization ceiling.
The three stages give:

| Stage | Exact E1 Ha | Measured effective normalization |
|---|---:|---:|
| Original fitted one-body words | 0.099249254 | 55.958510037 |
| 24 exact word-only passes | 0.025216422 | 55.958510037 |
| 8 further cross-row passes | 0.024969461 | 55.958510037 |
| 3 tight alternating passes | 0.018371187 | 56.375560469 |

No two-body word or coefficient changed. E2 remains 0.272287417 Ha
and fails the 0.020 Ha E2 gate. Selecting a tight train-time
normalization is not a verifier change; the candidate is priced
after emitting its actual words. Exact emitted **8,974 T/pass** (**24,927 total**), scored **Q391**,
peak ANGLE **Q120**. All **245,760 dirty and padded forward XOR and
undo checks** pass. Measured whole product **549,461,975.97**
is **6.107064× before E2 rejection**, **20.55% below** the
691.621M rung cap, and 1.0% above the original E1-failing
543.997M seed. Native offset fitting after lattice warming uses
under 6M more budget than that seed, compared with about 76M when
moving offsets from the first sweep. No full official pass is claimed.

Reproduce in the same pinned physical kernel/emitter environment:

```sh
python polish_e1.py "$NORMALIZED272" "$OUT/lattice" \
    --arms lattice_only --rounds 24 --stop-at-E1 .0199
python pair_rows.py "$OUT/lattice/lattice_only.npz" "$OUT/pairs" --steps 8
python polish_e1.py "$OUT/pairs/pair.npz" "$OUT/tight" \
    --arms alternating --rounds 9 --iterations 32 \
    --max-cost-product 12250000 --stop-at-E1 .0185
python price_and_audit.py "$OUT/tight/alternating.npz" "$OUT/exact"
```

[Frozen word trace](frozen-lattice.json) · [Cross-row pair controls](frozen-pairs.json) · [Tight alternation](tight-trajectory.json) · [Exact lookup/word audit](exact-audit.json) · [Archive and circuit hashes](pin-manifest.json).
