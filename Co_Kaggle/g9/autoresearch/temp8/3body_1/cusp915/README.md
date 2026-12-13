# n915: preserving alignment helps the smooth rotation, not the score

**No offer.** Giving already-aligned neighbors the same angular turn
recovered **12.97% of the smooth gradient's excess width** averaged over
the two signs. Both signs were still wider than their constant-rotation
controls and the literal S13 packing. This closes the registered test;
no extra amplitudes, angle optimization, lifts, or submission.

| RMS turn (rad) | Component field | Smooth field | Constant field |
|---|---:|---:|---:|
| +.001 | 30.739244001698 | 30.739406065377 | 30.738465829069 |
| −.001 | 30.739243995282 | 30.739408422066 | 30.739057204704 |

Sides above use the largest of the three saved-byte v20 readings. The
literal and round-trip S13 side was **30.73814901119267909756887412846829306528052158085024**.
Raw default-parser stress failed; fixing it is not credited. The
unchanged guarded and zero-angle refit widths were respectively
30.738149040931 and 30.738149040931 at this precision. All controls
except the prerequisite guard are reused from [strip915](../strip915/README.md)
at eb1d6e130bd8dcf4417806f2ba5bce7bb427548c. The new guard matched
the old bytes exactly. The closest new side lost by .001094984090 to
literal S13. Smaller is better.

## Why this differed

Of the prior 34-tile strip's 71 internal contacts, 49 had relative
bearing below 1e−6° in magnitude modulo 90°. They formed groups of
14, 7, 7 and six singletons. Give each tile its group's mean y, then
center and population-standardize the 34 values (sd 2.17303770256).
Turn by ±.001 times that field without changing the other 881 angles.
Aligned edges retain their relative angles; neither group rigidity
nor continued contact is imposed on the centers.

For relative angle d, the native-axis separation requirement is
H(d)=(1+|cos d|+|sin d|)/2. Sum the change in H over internal
contacts and average over signs. This drops from .007311260473
(smooth) to .000455185142 (component), a **93.77% reduction**;
the constant field pays zero. Corresponding 39-edge boundary totals:
−.000012174169, −.000012456795, −.000009865495. These unweighted
local sums are not width bounds or scores.

The two signs invalidated respectively 22/27 and 22/28 old x/y
through-planes by ≥1e−6. Of these, 13/17 and 19/25 again lay on
near-contact through-walks. Second-LP x/y wall shares were about
.74217/.25783 on both signs. These are descriptive numerical
multipliers, not exact certificates. Four of four calls returned
optimal on the prescribed planes. Trial CPU including the source,
guard and endpoint checks was 16.618 s. The guard and both new exports
passed all 418,155 physical pairs, wall and trust checks and all
three v20 routes. The two changed layouts had minimum independently
computed gap >9.60e−10 and minimum guarded box wall margin >4.99e−10.

## Replay without fitting

    sha256sum -c checksums.txt
    RECHECK=1 sh run.sh audit out | cmp - audit.json

The replay rebuilds the aligned groups, checks hashes and saved control
records, the four stored primal/dual systems, all new CSVs and their
physical diagnostics. RECHECK=1 reruns v20 on the unchanged guard and
two changed CSVs. See PLAN.md for scope and caps and out/trial.json
for sign-specific results, field, groups, hashes and exact reader widths.

Default scratch layout: root ../../ with s13.csv, seam/,
research_astra_solver/{compact,orbits} and local_replay/. It uses
the prior model.py, trial.py and out/ from ../strip915/sealed or
../strip915; model code, source metadata, old trial log and required
control CSVs are hash checked. For relocations supply absolute paths:
`RECHECK=1 sh run.sh audit out /path/to/g9-temp8 /path/to/local_replay /path/to/strip915 | cmp - audit.json`.
No need to rerun a trial.
