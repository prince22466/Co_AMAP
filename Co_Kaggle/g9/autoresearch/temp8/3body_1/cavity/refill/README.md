# Can the compressed 41-square exterior be refilled without old tile labels?

**Both independently searched pose pools top out at 60/65: 41 frozen plus
19 inserted.** Each pool divides into two conflict components with capacities
8 and 11. No per-hole counts, bearings, or missing donor centers are given to
the insertion algorithm. Increasing the pool from 668 to 987 legal sites did
not improve its exact finite maximum. This is **not** an impossibility result
for arbitrary positions or bearings in that exterior.

| Pool | Independently generated sites | Maximum additions | Verified total |
|---|---:|---:|---:|
| Frozen-boundary contact events + short translations | 668 | 19 | 60 |
| Above plus adaptive sequential insertion events | 987 | 19 | 60 |

Both saved 60-tile witnesses pass pinned v20 decimal, pandas round-trip, and
default parsing at side **8.485535305932744**. This is the side of a 60-tile
partial reconstruction, **not an improved n=65 result**. Need 24 additions;
five are still missing. No competition submission was made.

## What the tests isolate

- **Fixed input:** S13 n=65, same two 12-tile interfaces released and same
  pre-squeeze as `../surgery/`. Freeze the 41-square exterior exactly. The new
  site generator receives just those retained poses, the container side
  8.48553590593, and six allowed bearings (0°,15°,30°,45°,60°,75°). It does not
  receive any removed poses or labels.
- **Pool 1:** At each bearing, build the feasible-center arrangement bounded by
  the walls and the fixed squares' forbidden polygons. Use unblocked vertices
  plus one- and two-step translations and diagonals in that bearing's basis.
  Filter every new pose against the entire frozen exterior and walls.
- **Pool 2:** Begin with pool 1. In each of 12 sequential build-outs, every
  selected full-size square becomes a new obstacle. Recompute the continuous
  feasible-region vertices, so later sites need not occur in the initial
  arrangement. Vary sweep direction and mild bearing bias; keep the chosen
  site and two alternatives per step. Sequential chains found 13–17 additions
  alone. The optimizer can recombine sites across *all* chains/holes.
- **Search:** For a finite pool, solve maximum compatible subset component by
  component with bitset branch-and-bound, a coloring upper bound and safe
  dominated-vertex elimination. The pinned metric certifies the 19-tile
  *lower* witness; the combinatorial optimum on a separate, conservative
  conflict graph certifies the *upper* bound. Only strictly overlapping pairs
  are excluded from that graph: it uses the exact decimal pose strings, rational
  Taylor bounds for sine/cosine, and outward integer projection
  bounds. Uncertain near-contact pairs are retained as compatible. The relaxed
  graph also has maximum 19, so exact contacts cannot account for the shortfall.
- **Positive control:** Two masked artificial chambers have capacity for three
  inserts. Prescribing 2 left/1 right cannot work because the entire left
  center mask has diameter below 1. The global selector finds 1 left/2 right,
  choosing a 45° central square and two axis-aligned squares; all v20 routes
  accept. These masks apply only to the fixture, never the real donor.

The independent replay permutes the sites and re-solves the conservative upper
bound, re-reads both saved CSV witnesses, and compares 55 small arbitrary
graphs with brute force. No continuous all-angle disk exclusion is claimed;
the predeclared stopping condition was reached by both pools.

## Replay

From the cloud `g9-temp8` checkout:

```sh
sh research_astra_solver/refill/run.sh s13.csv research_astra_solver/surgery/cuts.json research_astra_solver/refill/replay local_replay
```

In the repo pass the S13 CSV, the saved `surgery/cuts.json`, an output
directory, and `Co_Kaggle/g9` as metric root. Keep the parent solver, siblings
`three/`, `compact/`, `surgery/` and existing `seam/` geometry. Single CPU
worker, no network. `summary.json` gives the independent replay and hashes;
`receipt.json` gives all finite components and parser receipts. Pool CSVs
preserve float round-trip precision; partial witness CSVs use the same decimal
text validation as the submission evaluator.
