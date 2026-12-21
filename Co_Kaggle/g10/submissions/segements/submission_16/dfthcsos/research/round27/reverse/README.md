# Reverse-priority longer exact profile

Starting from the R27 legacy 0.160851 Ha E2 archive, repeat metric
profile geometry in the opposite group order, raising the optimizer
allowance to 114 steps per group while keeping exact finite lattice
acceptance. The same-seed frozen refit ends at **0.160438319 Ha**;
the trained archive reaches **0.151444902 Ha** exact E2, a 5.61% gain.
Dimension and lookup bit precision remain the same R33/B59/C28 at b7.

Physically normalize the chart and regenerate one-body words with
the aligned lattice/offset control. The unchanged molecular word
kernel gives **E1 0.017093828 Ha (pass)** and **E2 0.151444902 Ha
(fail)** on this exact same output. Exact recompilation and all
245,760 dirty/XOR/padding and undo checks give **9,334 forward T**,
**25,647 total T**, peak ANGLE Q120 and scored Q391. Effective
normalization is **59.57949599**, giving **597.461815M** or
**5.616425× before the E2 rejection**. This is not a scored result.

```sh
python wave_profile.py "$S14" "$LEGACY_RAW" "$OUT/profile" --steps 114 --power .40 --span 7 --reverse
python normalize_light.py "$OUT/profile/metric.npz" "$OUT/profile/receipt.json" metric "$OUT/physical"
bash transfer_e1.sh "$OUT/physical/chart.npz" 10300000 "$OUT/joint"
```

[Matched profile](profile.json) · [Measured normalization](normalization.json)
· [E1 trace](e1-polish.json) · [Joint exact resource audit](exact.json).
