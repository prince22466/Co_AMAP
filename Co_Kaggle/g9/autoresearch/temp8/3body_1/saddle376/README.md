# Sealed replay

Four parts reconstruct one 647,684-byte gzip archive, SHA‑256 `e94789ed281be5a40bd8e0bad92b2172924445f85f15e86990711e6cee0861fd`.

```sh
cat evidence.part00 evidence.part01 evidence.part02 evidence.part03 > evidence.tar.gz
sha256sum evidence.tar.gz
tar -xzf evidence.tar.gz
cd saddle376
sha256sum -c checksums.txt
RECHECK=1 sh run.sh audit out /path/containing/s13.csv /path/containing/autoresearch | cmp - audit.json
```

Pass directories, not individual files, for the two final arguments. This is a static saved-byte replay with the pinned v20 metric; it does not rerun fitting.

---

# n376: the lower three-tile seat lost all three full-box comparisons

**No score or method win.** The new seat needed less neighbor movement
and caused smaller residual conflicts at its boundary at all three
tested angles. Once all 376 tiles had to fit, it lost to the opposite
angle at all three. Every full endpoint, including the zero-angle
refit, was wider than S13. No other group or transfer was tested.

| Angle change (rad) | Local L1, A / C | Worst boundary clash, A / C | Full width A | Full width C |
|---:|---:|---:|---:|---:|
| .03 | .100 / .217 | .0262 / .0383 | 19.88053735 | 19.87984040 |
| .10 | .317 / .707 | .0825 / .1203 | 19.89175238 | 19.89173060 |
| .18 | .570 / 1.292 | .1440 / .1825 | 19.90562252 | 19.90451525 |

The reference is the exact decimal/round-trip side
19.87600567946328677063796330833544599480629185975137,
not the failed raw default stress parse. The common dilation control
19.876005698339296 passed all three routes; the zero trial reached
19.876161228059623. The registered price was 19.87500. The only widths
in the table are the worst **attained** v20 sides over all three saved
parses, not the slightly larger guarded LP bounds. No submission.

## Physical intervention

Source SHA and group SHA are in `out/result.json`. IDs, signed normals,
rates and old selected-branch weights were fixed from the n376 records
of `research_astra_solver/coupled/selection.json` (see the hash and
minimal metadata excerpt in `common.py`). That earlier experiment fit
n338, not n376. The old newseam 376→415→456 study checked a transfer
assignment only. Here there is no label transfer, deletion or replacement.
The two faces belong to **one** tile, unlike the separated-pair test or
n499's parallel docks.

Take the top tips of upright shoulders 318,319 as (−g/2,0),(g/2,0).
The old g=0.8760056794631952 agrees with side−19. Cap 10 has bearing
−θ modulo π/2, θ=.42142406886158. Increase θ by α (A) or decrease by
the same α (C); in each case contract g by .05α. With the new g,
s=sin θ, c=cos θ, t=c+s, and η=2e−7, use

    center10 = ((c−s)(gt−1)/2, t/2−gsc) + η (s−c,t).

The signed distances to the two tips along (s,c), (−c,s) are
1/2+η. From the bottom vertex the projected tip locations along the
two finite edges are gc−η and gs−η (both strictly in (0,1)).
The triplet spans 2+g by 1+t−gsc+ηt. Before guards, the original
top stood .994581 above the tips; A lowers it to .992790, .989020,
.985861 while C raises it to .997477, 1.003630, 1.008807. This
analytic effect concerns the three squares alone.

Actual cap neighbors 5,13,19 also touched within 1e−6. Include all
17 original tiles in the radius-2.25 collar, preserve the two tips
rigidly and require all 136 pair and 68 wall checks there. All seven
collars fit at the price. Boundary clash means maximum true SAT
penetration between that **isolated** collar and the 359 untouched
outer tiles restored in their original positions; these starts are
not legal final layouts. The zero seed also had 12 boundary overlaps.
The unchanged source and all returned endpoints have wall-to-wall
contact walks avoiding the trio on **both** axes (1e−7 proximity).
An undirected walk is not a force certificate. Terminal LP multipliers
describe selected halfspaces only: e.g. 11 of A03's 376 positive pair
rows are actually separated by >1e−6 on a different physical axis.
The 1e−6 wall list uses the attained span, while the 1e−7 path test and
LP reactions use the guarded LP width. The former list differs by
one borderline wall (tile 344 right in A10) if the latter width is used.

## Verification and scope

The protocol is in `PLAN.md`. Seven collar plus seven final LPs
reported optimality **only in their fixed branches**, no timeout.
8,616 / 8,680 true square objective calls; 35.03 single-core process
seconds including build and in-trial verification. No extra fit.
Every returned endpoint and unchanged guarded control passed pinned
v20 through literal decimal, pandas round_trip and pandas default.
Physical checks per full geometry and route: 70,500 pairs, 1,504 walls,
finite contacts and trust limits where applicable.
`*.collar.csv` and `*.terminal.csv` are intermediate diagnostic inputs,
not offers. The remaining CSVs are the checked full endpoints and guard.

From this directory with the usual G9 scratch layout:

    sha256sum -c checksums.txt
    RECHECK=1 sh run.sh audit out | cmp - audit.json

Static replay checks hashes, original admission, saved collars, boundary
conflicts, independent corner SAT, exact finite-support arithmetic to
floating tolerance, trust bounds, branch balances and score comparisons.
RECHECK=1 reruns the three v20 routes on all final bytes in addition
to the source routes; omit for faster static checks. To replay from
a different checkout, append the directory holding pinned s13.csv and
the import root containing autoresearch/common/metric_v20.py after
`out` before the pipe. There is no solver call in this replay.
The archived one-shot generator in trial.py also uses the pinned
`research_astra_solver/corner456/bevel.cpp` kernel in true-square mode.
