# n212: the next Hall tier, **incomplete**

**No 212 and no candidate to fit.** With six unrestricted departures,
a minimal shortage of places in this specific grid of mandatory blockers
must involve **five or six blockers**, hence six or seven of the seven
free returns. A profitable small local defect cannot be padded to six by
loosely coupled relocations elsewhere. This is a necessary statement,
not exclusion of six departures. No new score or positive witness.

This packet extends the chart in `../astra63_birthbound212` by one
departure only. All interpretations of its geometric scope and numerical
bounds carry over: W=15 closed, n211 S13 centered on (7.5,7.5), 205
guarded roles independently ±.010 x, y and rad modulo π/2. All seven
remaining seats can be anywhere, at any bearing. No S/T pin, rank or
rigid module. The prior physical calibration checked the 211 input
with all pairs, walls and four v20 readers. No new CSV was generated.

## The useful complete part

`prefix.py` / `prefix.cpp` / `prefix.json` count the entire connected
signature universe and complete the geometric tests **only up to h=4**.
Here h is the union size of an inclusion-minimal Hall-deficient subset
of returns, not the number of departures (which is always six). Each
of 490,000 candidate-center cells has a nonempty tag of registered
obstacles that surely conflict with the free square there, even after
guarded displacement. Assignment of a center on a cell edge may choose
either cell. For the Hall argument, incidence tests, disk tree and
outward arithmetic see the preceding packet and its pinned geometry.hpp.

| h | connected | after tag incidence | coarse-1 survivors | disk tree survivors | sharp extensions tested | open |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 211 | 211 | 0 | 0 | 0 | 0 |
| 2 | 778 | 419 | 5 | 0 | 0 | 0 |
| 3 | 3,662 | 1,192 | 55 | 3 | 405 | 0 |
| 4 | 19,103 | 5,282 | 481 | 21 | 1,390 | 0 |
| 5 | 105,518 | not tested in prefix | | | | unknown |
| 6 | 604,644 | not tested in prefix | | | | unknown |

For every disk survivor, **all** choices of 6−h extra deletions in the
local shortlist are tried. The shortlist includes every non-H guarded
role within 1.5 (per coordinate) of any rectangle for a return tagged
inside H. All still more distant roles are ignored. If a real deletion
is outside this shortlist, delete one additional local neighbor instead:
this only relaxes restrictions. The unspecified 6−h returns are ignored
for this rejection. The allowed positions of the h+1 actual physical
returns themselves still have to survive simultaneously, including
their mutual separation. Discarding the other jobs cannot create a
false rejection. Both lost counters and open counts in h≤4 are zero.

Equivalently, **every subset of ≤5 of the seven new seats must admit a
distinct assignment to its mandatory blocker labels**. A minimal
deficient set exists for all seven because there are only six released
labels. Thus a possible construction has at most one spare deletion
relative to that critical set. It need not follow from a single rank
or any particular symmetry. This is a tag/guard theorem, not an
assertion about six distinct physical bearing changes.

## Partial efforts at h=5 and 6

Two earlier bounded scans did not reach the full frontier. Their search
prefixes overlap each other and the complete smaller-defect pass; **do
not add** them. Root order 108,134,161,11,162,210,141,105,14, then all
other indices ascending. Frontier bit iteration in increasing index
order identifies the exact cases visited, including the last interrupted
case. The work counters are checked at multiples of 32,768; an
interrupted mask, a branch skip, a 63-node overflow, or a coarse
unresolved state is never a solution or exclusion.

* `replay.py` / `hall6.cpp` / `receipt.json`: first full depth-first
  traversal. Four size-six disk survivors reached four sharp checks.
  The disk branch ceiling stopped it at 950,022,860 tree calls.
  Only 215 of 604,644 h=6 masks were entered. Count the last as
  unfinished: 604,429 untouched plus one conservatively open.
* `continue.py` / `continue.cpp` / `continue.json`: shifts priority to
  h≤5 before the six-node frontier; uses a different split order and
  individual call guards. Stopped at 4,904,951 sharp calls. Of 105,518
  h=5 masks, 2,858 were entered, **102,660 untouched**. At h=5 the
  prefix records 62 disk survivors, 825 sharp extensions entered,
  12 disk skips, 27 sharp extension skips and possibly an interrupted
  final mask. Conservatively allow up to 40 further open masks in that
  prefix; skips on the same core need not be distinct. h<5 skips are
  superseded by the prefix check above. h=6 did not start in this run.

Both scans emitted zero candidates. A disk-only success is not a
placement. A potential export would require resolved .020 tree leaves,
three further rounds of common interval and pair propagation, and a
single consistent choice of one angular bin per seat for all free
pairs. Any output would be limited to 12 departure masks, with center
intervals in microunits and a 64-bit bearing mask per seat (bin k
center (k−32)π/128, radius π/256). It would remain an outer test:
different pairs can still assume contradictory motions of the retained
hosts. Smaller defects would also lack 6−h actual returns. Here there
is no exported clearance estimate, seed, or fit-ready result.

## Budget and replay

From Co_Kaggle/g9, GCC/libstdc++17, pinned files in the prior packet, a single
local worker, seed zero, no random choices:

    python -B -m autoresearch.temp8.dotty_1.astra63_hallseed212.prefix /tmp/prefix212.json
    cmp /tmp/prefix212.json autoresearch/temp8/dotty_1/astra63_hallseed212/prefix.json

The complete h≤4 result and the exact h=5,6 denominator require only
that command. To reproduce the two **incomplete** research traces,
replace prefix by replay or continue; expected receipt filenames
are receipt.json and continue.json respectively. A slower machine
hitting a CPU/elapsed safety limit first will have a different prefix
and must not infer the original endpoint. No capped branch is proof.

| Pass | deterministic stop / actual outcome | CPU s incl build | elapsed s incl build | largest process KiB |
|:--|:--|--:|--:|--:|
| initial | disk calls >950M, 55s CPU / 83s wall fail-safe | 32.475 | 32.507 | 154,544 |
| continuation | SAT calls >4.9M, 20s CPU / 30s wall fail-safe | 11.789 | 11.821 | 156,720 |
| complete prefix | no stop, 10s CPU / 17s wall fail-safe | 4.780 | 4.826 | 156,208 |

Total executed 49.044 process CPU seconds and 49.154 elapsed solver
seconds over the three bounded runs, including compilation. The original
65 CPU / 100 elapsed aggregate budget was not exhausted; later passes
were limited from the **remaining** budget after each stop. No larger
tier or optimizer was run.


Independent portable replay verified all three stored receipts byte for byte, using 32.06, 11.68 and 4.42 CPU seconds respectively.
