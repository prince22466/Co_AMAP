# Connected contact exchange at n=72

Result: **no improvement over Submission 13**. The first fallback at n=72 is a side-9 grid. The best release in this lane reaches **9.000000402070585** and is an exact *mixed-bearing* packing (26 of its 72 tiles have >0.1° folded angles; max 43.5°), but it is longer than the grid. It is not a submission candidate. The same bytes passed pinned local Kaggle v20 as coordinate text, as a Python float round-trip, and after default pandas parsing and resaving. No Kaggle result.

## Method

For each of S13 n=68,69,70,71, select connected patches of size 5, 8 or 11, with anchors in the mixed-bearing seam, near the outer wall, and unrestricted controls. Grow a connected patch along nearby contacts, not along a fixed-width complete rectangle or a straight corridor. Generate prospective poses from joint intersections of support lines of nearby tile/wall configuration obstacles as well as deterministic coherent rotations/translations of the patch. Preserve old admissible poses; use spatial diversity to bound the number of proposals. All removed poses can be replaced simultaneously by a compatible subset. Check strict SAT and two levels of tolerated seed conflict (0.04, 0.09 only during search). At each seed level solve a finite compatibility-graph clique search with greedy color bounds and a fixed 150,000-node cap. Then release all edges and poses in the full arrangement before a fixed-axis LP repair and exact v20 gate.

Main lane: 216 contact pools; 205 finite maxima closed below the wanted count (the other 11 are 9 reached and 2 search-budget hits). Strict and 0.04-overlap pools reach only 71. Nine 0.09-overlap seeds reached 72 and all were re-fit; best certified side 9.000000402. This is a finite-pool result and does not prove n=72 can't be packed in a box smaller than 9.

Controls were generated analytically (not extracted from S13). Four axis corners plus a centered diagonal tile give the familiar five-square fixture. A two-layer axis frame around that geometry gives 17 in side 4.7071109 including clearance; releasing six axis sites and asking for seven replacements restores all 17 with ten fixed. All three validation routes pass. The latter is a planted recoverability check; it does not imply a genuine S13 improvement.

## Reproduce

From the repository's `Co_Kaggle/g9` directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch/temp8/dotty_1/ultra_exchange
g++ -O3 -march=native -shared -fPIC "$D/clique.cc" -o "$D/clique.so"
python -m autoresearch.temp8.dotty_1.ultra_exchange.search_clique \
  --input submissions/submission_13.csv --out replay_n72 --trials 6 --refinements 12
python -m autoresearch.temp8.dotty_1.ultra_exchange.junction \
  --input replay_n72/best_72.csv --out replay_junction
```

Source: `multi_exchange.py`, `search_clique.py`, `clique.cc`, `junction.py`. The unoptimized alternative MILP processes were interrupted when the VM disconnected; `n72/` and `n72_diverse/` are not completed results. Do not copy the generated `clique.so` into a PR.

Primary evidence: `n72_clique/receipt.json`; `n72_clique/best_72.csv` SHA256 `14f424ae2bd01830b5561ad1951f1fc476ba542d53d4fc6906473a2a2f0bfb3f`. The connected-control fixture `n72_clique/connected_control.csv` SHA256 is `7572387bbcd958562349ef1a8a51f58bcc9b14582249da295605c57f6bbbf701`.


A small matched follow-up targeted the intersection of one horizontal and two vertical nine-tile chains, choosing 6/10/14-tile corners instead of expanding the original donor sweep. The baseline's local chain lower bound is 8.9998005643 under simultaneous 0.004 center/angle radii (conditional only). Twelve lower-right junction models and twelve opposite-corner models yielded five and three full-count refinements, respectively. Best exact side at the junction was 9.000000160060478, versus 9.000000160248284 at the opposite corner; both remain above grid. All three v20 parser routes passed the best bytes, SHA256 `ffeb3ad3804a2386e4dadaee495d0f63ccad6c170203dc0772acd9b43e1f1eaa`. See `junction/receipt.json` and `junction/best.csv`. No offer.
