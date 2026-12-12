# Recovering the released squares is part of the test

**No-go for deletion width as a permission to fit.** On the 20 held-out
synthetic stress fixtures, releasing supports from both axes shortened the
remaining layout in every case. Only **11** choices returned all pieces
and retained a gain. The mixed arm did beat the controls in total realized
width saved; it did not reliably identify the feasible cuts. No production
layouts, numerical optimization, empirical competition gain or real-data
accuracy claim is involved.

## Results

| Arm | Shorter after deletion | All returned | Returned AND narrower | False positives | Deleted → realized savings |
|---|---:|---:|---:|---:|---:|
| Mixed pressure | 20 | 11 | 11 | 9 | 22.50 → 11.75 |
| Single family | 15 | 10 | 5 | 10 | 5.00 → 1.50 |
| Fixed random | 10 | 17 | 7 | 3 | 12.50 → 8.75 |
| Feasible reference | 19 | 20 | 19 | 0 | 21.00 → 21.00 |

All columns count cases except the last (sum of toy side lengths saved,
not a normalized score). A false positive is a positive deletion benefit
without a full simultaneous return. A failed return retains the original
layout, earning zero. There is no second try. Four deliberately constructed
load patterns each share five return-capacity settings: these are paired
stress cases, **not twenty independent samples**. Do not extrapolate the
ratios or treat the feasibility reference as a budget-matched predictor.

| Pattern | Mixed successive active supports | Diamonds removed | Mixed positive returns / 5 |
|---|---|---:|---:|
| A | H0 → V0 → H1 → V1 | 4 | 1 |
| B | H0,H1 → H1 → V0 → V1 | 2 | 3 |
| C | H0,V0 → V0 → H1,V1 → V1 | 0 | 5 |
| D | H0 → V0 → H1,Rx,Ry → Rx,Ry | 3 | 2 |

At D's last decision, only the immovable reserve posts bind, so the
frozen zero-weight fallback applies. Pattern A with bays (0,1) illustrates
the problem: mixed removes IDs 1,8,4,14 (four diamonds). Each diamond
can fit a bay by itself, but the two bays together accept at most one
diamond alongside three uprights. The reference returns IDs 1,5,9,12
(one diamond), attaining exactly the same 1.25 relief that the four
diamonds promised only on deletion. One bay pair is the only change
between A's successful and failed recovery conditions.

## How to verify

1. Read FROZEN.md (commitment SHA-256
   484d63bf51e7cbcafda81348c6053dfa3db235bbac4f4e8f0f0ee74fcbb850d5).
   The calibration has two trains; the held-out stress set adds parallel
   trains, a second bay and new active-support sequences. The selectors
   do not see bay levels. Pressure here is an exact subgradient of the
   maximum of support lengths, **not** a numerical LP dual. On ties
   each active length gets equal weight. Releasing a piece reduces only
   its train length, then other trains or reserves can take over.
2. On a common line the axial half-span is 1/2 for U and √2/2 for D.
   Sums of adjacent half-spans are necessary and sufficient pitches:
   the U–D diagonal test needs 1+√2/2, larger than the axial test;
   for D–D the diagonal test gives √2. U–U needs 1. The prescribed
   slide-to-post endpoints therefore attain the line minima.
   Every bay is shorter than 3, forcing two returns per bay. A level-j
   bay seats exactly the pairs with at most j diamonds. The minimum
   feasible width can thus be computed by grouping all removal masks
   by diamond count, keeping the narrowest per count, then filtering
   by sum of levels. The selected masks also undergo a separate explicit
   split of IDs between bays. Weights never depend on that split.
3. Full-pose checks are independent of load labels. Check all x/y walls,
   axis and diagonal separating directions applicable to every pair,
   unchanged ID sets and bearings, and exact endpoint width. The origin
   and reserve posts are real upright squares. All other fixed structures
   lie behind the reserves; each realized witness is checked in full.
   The three two-piece calibration cases return the strongest pair only
   in level 2, rejecting levels 0 and 1. The held-out reference enumerates
   1,820 masks per train pattern, then certifies the winning physical
   endpoint for each bay setting. In all, 22 calibration and 158 held-out
   endpoint audits check 49,604 pairs and 17,008 wall inequalities,
   counting repetitions across arms and settings.
4. Run `sha256sum -c checksums.txt && python3 -B check.py | cmp - first.json`.
   Standard Python, no extra packages. The first run used 0.514 process
   CPU seconds. Timing goes to stderr and is not expected to match.
   In the receipt, [a,b] for lengths means (a+b√2)/8. Each audit vector
   lists tile count, pair checks, touching pairs, wall checks and touches.
   The script refuses a changed protocol hash.

The return bays and fixed-bearing motion model are intentional restrictions.
This tests feasible endpoints, not collision-free trajectories or the full
set of possible relocation positions.
