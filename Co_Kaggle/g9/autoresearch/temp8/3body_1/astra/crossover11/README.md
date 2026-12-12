# n11: a real two-parent repair, below the calibration threshold

The child is **0.0020601653 narrower than the better cold parent** and **0.0014148179 narrower than the matched control**. Both are below the predeclared 0.003 minimum. The child is still **0.02933824 wider than S13**. No transfer, further optimization or score offer.

| Full 11-square layout | Worst side over the three pinned v20 routes | MILP nodes |
|---|---:|---:|
| A: relaxed double reflection, seed k=25 | 3.908481991301770 | — |
| B: difference map, seed k=26 | 3.920570722813797 | — |
| [Control: whole graph from one parent](out/global.csv) | 3.907836643867839 | 51, solved |
| [Child: choose parent per edge](out/hybrid.csv) | **3.906421825988532** | 4,096, node limit |
| S13, scalar comparison only | 3.877083590 | — |

## Source and gate

Board `bbc7bca`, a controlled repair calibration, not a held-out leaderboard estimate. Both sources were independently generated in the earlier [cold race](../replicas/README.md), with different random-start hashes; neither supplies target poses. No S13 layouts were read. The original source files, seeds **k**, completed solver **steps**, and public-to-the-team byte digests:

- `racebest_1_11.csv`: k=25, **465 steps**, SHA-256 `e2d3935d86b9430f96f4792a45c60ad537cc3faf53ab99676ff1bf4cc98c89de`.
- `racebest_2_11.csv`: k=26, **1,300 steps**, SHA-256 `4454ebe90385d30117abd1e385a9198702fd8f24a658b7a6e766d9694c8ad4bb`.

The [admission receipt](out/admission.json) records initial hashes, source verification, and the match. Center both layouts on their physical bounding boxes and minimize center RMS over eight D4 transforms and Hungarian assignments. Match each B local axis to its nearest A axis modulo 90°. The best RMS was 0.091186 (minimum 0.04). For pairs within 1.70 in the donor, six A face assignments failed by >0.0001 when transported into B, and seven B assignments failed in A (minimum three each way). Both files were accepted through literal decimal, pandas round-trip, and pandas default routes.

## What changed

For each of 55 unordered pairs, encode the best signed separating normal as owner, local axis, and sign. The [decoder input](out/codes.json) contains only these codes and two sets of 11 bearings, **no centers**.

Both arms choose each tile's bearing from its matched A/B alternatives and solve all 22 center coordinates freely. The control ties all 55 face choices to a single A/B bit. The child chooses independently for every pair. A selected normal moves with its owner’s selected bearing. For face normal u and pair i,j, the required separation is

```
u · (center_i − center_j) ≥ (1 + |cos(θ_i − θ_j)| + |sin(θ_i − θ_j)|) / 2 + clearance.
```

With owner bit and face bit fixed, the partner bit linearly interpolates its two support values. The conditional rows use the full center range [0.5, 3.5] from the side cap 4. Each arm gets one MILP (15 seconds, 4,096 nodes, one thread) and one fixed-bit continuous center LP, with 1.5×10⁻⁷ clearance. The v20 sides are from serialized physical endpoints, not relaxed solver bounds or padded wall objectives. See [solver statuses, timings and choices](out/result.json). The hybrid has a verified feasible incumbent, **not an optimality certificate**.

## Did the child actually use both topologies?

Yes, within the two inherited options at the achieved child geometry. Eight pairs require A's face and one requires B's. On pair (2,10), B's signed separation clears by 1.5×10⁻⁷; A's misses by 0.00430737. This does not preclude some third plane. A separate [65-digit check](out/audit.json) computed both squares' supports directly for all 55 selected faces under every parser. The smallest selected clearance across the two endpoints exceeds 1.49999997×10⁻⁷. The signed-face condition passed, but the improvement threshold did not.

## Replay the frozen outputs without another solve

From this directory, with adjacent solver helpers and NumPy, SciPy, pandas and mpmath:

```sh
sha256sum -c checksums.txt
./run.sh out audit
```

`admission` records the original source-selection mode; `solve` records the original one-pair experiment. No replay of the bounded MILPs is needed for the static audit. A different solver version can find a different feasible child before its node limit.
