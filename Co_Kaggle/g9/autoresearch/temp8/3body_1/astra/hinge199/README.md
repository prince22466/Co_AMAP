# n199: a stationary wall pair stops the only admitted S6 hinge

**No score offer.** The one admitted moving branch can change the lower y support but cannot shorten the loaded core in x. Two stationary squares alone prove that the wall-feasible angular set is empty. No outside-center fit, free-angle polish or further target was attempted.

## Material admission only

Board `625c936c`. Read the [unmatched archived S6 input](../../research_astra_solver/archive_branch/seed_199_s6.csv) directly, not the S13 n199 source or its matched contacts. Its full 199-square side is **14.61469119230215** on each of the pinned v20 decimal, pandas round-trip and default routes. A qualifying open interval in [−5°,5°] had to fit the loaded core within 14.61458985 and have no collisions inside it. A pass would only justify a new request to try placing the rest.

For each original pair, take the signed physical separating normal of largest margin. Solve the **dual only** of the fixed-bearing center LP: maximize the weighted sum of required supports using nonnegative reactions, force balance per tile, and total upper-wall load 1. No candidate centers are fitted. The numerical dual gave 14.61468986112638, maximum balance error 1.12×10⁻¹⁶, **27 pair edges, 27 tiles and five walls** at load above 10⁻⁷. The dual is an instrument for locating a material joint, not an unrestricted lower bound. It is not the earlier cross-layout certificate.

Processing loaded pairs: reject cycles first (8), gaps above 10⁻⁷ in absolute value (13), parallel contacts (5), and off-face or near-endpoint contacts. Rank survivors by descending load and original IDs; cap at four, moving the smaller connected branch. Only **[1,45]** remained: pressure 0.6881178, absolute tangent offset 0.353173161 on the half-length 0.5 face of ID 1. The pivot would be ID 45's material corner. The source retains a small **positive gap of 9.99803×10⁻⁸**; this is not literal touching. The pivot model preserves that gap. It never snapped the two tiles together.

## Exact angular obstruction

The two moving tiles would be 45 and 46. Recomputing the physical vertices at 75 decimal digits gives the following width controls:

| Loaded set | Width |
|---|---:|
| All 27, hinge locked at 0° | 14.614691192300002 |
| 25 stationary tiles, no moving tiles counted | 14.614691192300002 |

For any hinge angle, IDs 59 and 197 remain stationary relative to each other. Every unit square contains a disk of diameter 1. Their enclosing x span is therefore at least

```
x197 − x59 + 1 = 13.6146911923 + 1 = 14.6146911923
14.6146911923 − 14.61458985 = 0.0001013423 > 0.
```

This last computation uses exact source decimals, not trigonometry or a sampled angle. A common translation cannot help. This rejects the whole continuous interval **before** testing collisions. It does not exclude other load decompositions, moving the stationary support, or any unrelated n199 construction.

[Initial three-route checks and S6-only graph](out/graph.json) · [Locked and moving wall tests](out/events.json).

## Replay

From this directory, with adjacent solver helpers and NumPy, SciPy, pandas, mpmath:

```sh
sha256sum -c checksums.txt
./run.sh /tmp/hinge199-replay graph
./run.sh /tmp/hinge199-replay events
```

The optional third parameter is the g9 import root. The LP selection was made with SciPy 1.17.0; on a degenerate optimum another solver may return different dual reactions. The wall arithmetic itself needs no solver.
