# Do two coordinated phase changes shorten the n=65 donor?

**No.** The source is S13's 65-square construction: 25 squares turned 45°
between 40 axis-aligned squares in four staircases. Source side **8.53553390593**;
strict target **8.53543390593**. No full-size result beat S13.

There was one useful positive result: with two separated 12-tile interfaces
open, the remaining 41 squares fit at **8.48553530593** on all three pinned
v20 routes. Neither interface alone permits this while the retained contact
directions and bearings stay fixed. Reinserting and regrowing the 24 tiles
loses the gain. This is a verified **partial packing**, not a competition offer.

## Matched full-size trials

A changes one axis-aligned tile into a diamond; B changes one diamond into an
axis-aligned tile at another interface. Both together preserve the number of
diamonds. Each active neighborhood temporarily shrinks to side 0.64 and
regrows in five stages; both focal bearings stay pinned during growth. All
centers and other angles are globally deformable, and separating directions
are recomputed throughout. The final pass unpins the cores, restores every
tile to unit size, and fits a legal full layout before scoring. Arms within
each column receive the same source, target, stage schedule and fit budgets.

| Enabled surgery | 6 tiles / patch | 12 tiles / patch, global pre-squeeze |
|---|---:|---:|
| Neither (processed control) | 8.535556054 | 8.535550127 |
| A only | 8.596194150 | 8.596194921 |
| B only | 8.770749626 | 8.771380298 |
| A+B | 8.770784004 | 8.771033775 |

All table entries are decimal-route side lengths, each accepted by all three
v20 parsers. The processed control is distinct from the original S13. The
solver sometimes needs extra clearance to serialize a valid fit; first-route
rejections are retained. The methods are bounded heuristics, not exhaustive
search. In a separate two-interface damaged control, neither/A/B all still
overlap, while the paired phase restoration yields a legal 14-tile fixture on
all three parsers. That control starts damaged and does not improve S13.

## Which changes can affect the side?

`cuts.py` builds signed separating inequalities on touching donor pairs and
the wall constraints. It drops all constraints touching candidate patches,
allows the remaining centers to move anywhere, and minimizes the box side.
Among separated neighborhoods of six nearby tile centers, 28 northwest
staircase/diamond pairs satisfied the distance rule. For all **28**, a rational
dual witness certifies side ≥ **8.5355338923** if the selected outside signed
separating inequalities and outside tile bearings are preserved. This alone
rules out the strict target in that model. It does **not** preclude global
bearing changes or other contact graphs.

The larger screen tries 9/12/15/18/21 nearest tiles per interface while
requiring the two patches to stay at least 1.6 center units apart. The first
size showing appreciable joint benefit was 12. The two patches are ≥2.236
units apart (foci 8 and 60). The A-only and B-only dual lower bounds exceed
8.535533891; with both open, the relaxed touching-constraint LP drops to
8.047378541. That last number is an incomplete model bound, **not an attained
packing**. A separate LP retaining *all* pair separations among the 41 survivors
actually drove the box 0.049998 shorter. Its verified physical side is the
8.48553530593 value above. Global pre-squeeze plus joint regrowth still failed
at 65. Repeating small local phase flips is not warranted by these results.

`verify_duals.py` checks 31 witnesses using rational multipliers, exact integer
normal equations, a conservative rational lower bound on 1/√2, and the actual
source-angle strings. Claims apply to the particular retained inequalities,
not all possible packings. Input is S13 only; no external coordinates, GPU,
Kaggle upload or network access.

## Replay

From `g9-temp8`:

```sh
sh research_astra_solver/surgery/run.sh s13.csv research_astra_solver/surgery/replay local_replay
```

In the repository pass the S13 CSV, an output directory, and `Co_Kaggle/g9`
as the metric root. Keep the parent solver utilities and sibling `compact/`.
`cuts.json` contains the bounded screening and dual vectors; `dual_check.txt`
records their replay; `exchange.json` and `wide.json` contain all stage metrics,
processed controls, and parser receipts. One CPU worker.
