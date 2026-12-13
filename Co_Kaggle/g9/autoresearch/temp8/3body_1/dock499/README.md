# Sealed replay

The five parts reconstruct one 940,453-byte gzip archive, SHA‑256 `59fa5c4b18d3fc80224faa21a7ffa65953f17372d6523145e6d02053aa6140f9`.

```sh
cat evidence.part00 evidence.part01 evidence.part02 evidence.part03 evidence.part04 > evidence.tar.gz
sha256sum evidence.tar.gz
tar -xzf evidence.tar.gz
cd dock499
sha256sum -c checksums.txt
RECHECK=1 sh run.sh audit out /path/containing/s13.csv /path/containing/autoresearch | cmp - audit.json
```

Pass directories, not individual files, for the two final arguments. This is a static saved-byte replay with the pinned v20 metric; it does not rerun fitting.

---

# The pair shortens, but the complete packing does not

**No score gain.** At n499 the original decimal and round-trip side is
22.82700101638906618561359889570192556281588020242678. The raw pandas
default stress parse rejects it for overlap. Unchanged bearings and
center dilation by 1+10⁻⁹ produce a three-route control at
22.827001038216068, not a gain. The predeclared width gate was
22.826000000. All nine fitted outputs pass all three routes; none
beats either the original or the guard control.

| Changed pair(s) | A: dock at first bearing | C: split the turn | A − C |
|---|---:|---:|---:|
| 429 and 75 | 22.8810212153 | 22.8759809151 | +.00504030 |
| 338 and 29 | **22.8338446842** | 22.9076322220 | −.07378754 |
| 2 and 146 | 22.8469505348 | 22.8933356975 | −.04638516 |
| All three | 22.9155013606 | 22.9497743204 | −.03427296 |

The same-budget optimizer from the unchanged, undocked start returned
22.8273771735. A won three relative comparisons but missed the original
by at least .0068436678. These are four selected, partly overlapping
comparisons, **not** a passed method gate or a statistical win.

## The physical change

The earlier coupled/selection.json ranks these three disjoint owner
pairs highest in numerical LP weight among 28 eligible n499 contacts.
That earlier maneuver experiment itself ran on n338. Here we retain
both tiles and replace an oblique vertex-to-edge contact by two
parallel faces. A turns just the mate to the owner's axes; C rotates
the owner one third of the relative angle toward the mate, and the mate
the remaining two thirds toward the owner. Both spend the same total
absolute turn in each pair (22.80°, 23.35°, 23.94° respectively);
neither preserves the old contact skeleton.

In the new frame let n point from the second square toward the first
and let t be its positive quarter turn. The center difference is held
at (1+2·10⁻⁷)n + q t. Initially q is the original tangential
projection. The two arms' normal advances at unchanged tangential
projection are .154672/.078986, .157238/.046097 and .159874/.056466,
respectively. These are real changes at each **local** interface, not
promises that other neighbors fit. During the fit q can slide by .04,
with at least .06 shared face length. The pair midpoint has the same
axis travel as each free tile. The entire returned geometry, not a
point model or a deletion width, determines acceptance.

At A1 the original projection shrinks by .1572379566; the retained
faces overlap length .2633743343 along the tangent. The resulting
normal equality multiplier is about +.00001570, not zero. The hard
LP holds each other nearby pair on the most open signed face at the
terminal soft point. Of 615 positive pair multipliers on this branch,
55 refer to pairs with true separation above 10⁻⁶ along another axis.
Thus a binding **projection** need not be a physical contact. Even
the undocked branch has 13 such rows. These figures do not establish
a unique load path or claim another physical arrangement is impossible.

## Budget and audit

Board 70dbf1e9c318ef535b3a2ee11029b581e625fe4a; [frozen scope](PLAN.md).
One CPU thread, 58.486 process CPU seconds including compiler and
in-trial verification, 9,446/9,720 function calls, nine center LPs
under two seconds each. One pass in order zero, A0, C0, A1, C1, A2,
C2, A3, C3. Stage-one calls were 1,160,160,84,160,121,160,160,160.
Every second and third stage exhausted its fixed 360 and 560 calls.
All nine LPs reported success for the selected projections and bounds;
this is not nonlinear convergence or a global width bound.

* [Main receipt](out/result.json): group hash, raw and guarded controls,
  physical and parser results, final solver statuses and multipliers,
  seeds, timing, stage/callback evaluations. Each case has a terminal
  (not necessarily legal) CSV and separate final checked CSV.
* Each contacts.json.gz includes the positive pair and wall
  multipliers above 10⁻⁸, dock equalities and active displacement
  bounds, new and lost true contacts at 10⁻⁶, and physical wall
  incidences. These are descriptive solver diagnostics.
* [Static audit](audit.json): all 124,251 pairs and 1,996 wall checks
  per 499 per route. An independent corner projection check, using
  circumcircle rejection for distant pairs, validates the outcomes.
  Balance residuals using saved multipliers are below 2·10⁻⁶.
  Lists of positive-weight but physically open pairs are included.
  The audit checks a pinned n499 metadata excerpt and also compares
  the full selection archive if present. It never fits a layout.

Run from this directory in the G9 scratch tree with the pinned S13
and local_replay evaluator. To use a different installation pass
the base containing s13.csv and the Python import root containing
autoresearch/common/metric_v20.py as third and fourth arguments.

    sha256sum -c checksums.txt
    ./run.sh audit out | cmp - audit.json
    RECHECK=1 ./run.sh audit out | cmp - audit.json

The last command additionally replays all saved v20 routes. Solver
source is retained for review; do not treat a fresh optimization
as a byte replay. The optimizer additionally depends on the earlier
research_astra_solver/coupled/selection.json and corner456/bevel.cpp
with the hashes in common.py. Only n499 rows are parsed into poses.
No outside packing, further size, lift or upload.
