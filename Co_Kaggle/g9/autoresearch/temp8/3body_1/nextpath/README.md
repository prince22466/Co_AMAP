# Which support takes over after a break?

**No-go.** Whole-path clearance predicted the next limiting row more often
than nearest clearance, but both held-out topologies missed the frozen 60%
accuracy floor. The ladder also missed the 15-point advantage. This is a
synthetic constraint-identity test, **not** a packing experiment, model fit or
score. No target layouts, decoder outputs, or post-fit features are used.

## Reproduce

From this directory with standard Python 3 (do not use -O):

    sha256sum -c checksums.txt
    python3 -B check.py | cmp - first.json

The new timing record goes to stderr; it need not match first_time.json.
FROZEN.md was hashed and reported before the first score. The program checks
this hash. first.json includes a deterministic digest of all rows in the form
[index, predicted ID, baseline ID, true IDs, exact bound, treatment primary
tie count, baseline primary tie count, number of equally tight paths].

## Rule and limitations

After the old pin is removed, an edge carries clearance g along the compression
axis. The proposed priority is the sum of g and the two shortest clearance
paths from and to opposing walls. The comparator takes the smallest local g,
breaking ties with the total. Both reject unreachable edges, use both sweeps
and break remaining ties by row ID. This is an equal-operation comparator;
it does not assert that a raw unconnected nearest-row lookup costs as much.

For projected motion only, the summed clearance is exactly the bound on wall
motion. The size-8 control verifies this identity, not learning or transfer.
For the holdouts the oracle also has unknown transverse drift. From normal n,
with m=n_y/n_x, the displacement bound propagates as

    delta_v <= [g + (1+m*u_i) delta_i] / (1+m*u_v).

An internal drift factor in [1/3,5/3] can change between consecutive normals,
so the same observed input can yield different limiting paths. With a fixed
node drift the factors are positive: any path gives an upper bound and the
minimum incoming bound at each node satisfies every edge simultaneously.
The independent oracle enumerates all complete paths with rational arithmetic.
The drift fixture shows the ambiguity: one path has local projected gaps 2,0
and slopes −4/3,+4/3; its bound changes from 2 to 10 when intermediate drift
goes from 0 to 1/2. A competing horizontal path stays at 3. Neither predictor
observes drift. These drifts are deliberate hidden variables, not an estimate
of the distribution of physical tile motions.

## First frozen results

| Graph | Treatment | Nearest | Difference | Both / treatment only / nearest only / neither |
|---|---:|---:|---:|---:|
| 8-node control | 64/64 | 37/64 | +42.19 pp | 37 / 27 / 0 / 0 |
| 20-node braid | 123/256 | 64/256 | +23.05 pp | 44 / 79 / 20 / 113 |
| 26-node ladder | 79/256 | 50/256 | +11.33 pp | 30 / 49 / 20 / 157 |

Paired discordance reference p=1.79e−9 and .000636 on the holdouts under
the exchangeable-error null. Neither passes the conjunctive gate. Braid and
ladder had 1 and 4 oracle path ties, respectively, all on the same marked
row within each case. Primary key ties: 15/72 and 11/29 (treatment/control).
Every case counted once. Both predictors ranked the same 20 or 9 candidate
links in the respective holdouts. Six separate fixtures assert edge cases;
the drift fixture intentionally expects both predictors to be wrong.

First run: 3.0765 process CPU s including exact oracles, generation and timing
repetitions. 36,864 decisions per arm over 576 cases (64 repeats for timing):
treatment 0.7868 s, nearest 0.7969 s. No projection to a real LP/SAT, new
packing size or future score follows from these results.
