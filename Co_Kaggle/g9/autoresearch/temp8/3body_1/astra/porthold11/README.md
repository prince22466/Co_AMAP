# Contact-port holdout: the predeclared seam was absent

This test asked whether the previous synthetic three-square contact-port decoder could recover a *legal full 11* better than its normals-only control on one new cold packing. **It could not be tested on this source**: the necessary seam was absent. It is not a negative width comparison: neither optimization arm ran.

## Source and outcome
The fixed external source files here are the owned, previously saved `../replicas/race_2.json` and `../replicas/racebest_2_11.csv`. The selector reads the first `n=11` cohort from the general difference-map manifest, visits rows in recorded trial order, requires a saved-width checkpoint with three verified routes below the grid width 4, then matches the literal CSV bytes to its stored hash. The very first such checkpoint (trial index 2, seed label 26) is still present. No substitution, different solver arm, fallback target, S13 layout, or outside geometry. All three current pinned routes gave exactly **3.92057072281379661114077147675628059068409474061910** for this original full 11.

`PREREG.md` fixes the tolerance and local incidence conditions before inspecting the source (parent coordination board `760c642b`). There are **8** eligible single-corner contacts mapping to **8** different unordered pairs. Even after ignoring contact direction the graph contains **zero triangles**. None can supply three incident corner-to-interior-face observations of the orientation type required by the synthetic decoder. Independently, among the extrema on the width-defining axis/axes there are **zero** with sole ownership exceeding the 1e-4 gap to the second square. Either failure suffices. The classifications agreed at 60 and 85 decimal digits. The geometric thresholds are a fixed proxy for near-contact in this numerical source, not a statement that all possible contacts are absent.

`eligibility.py` is the encoder stage; it emits aggregate checks and not the hidden centers or ports. No reading of the held-out tangential values by a decoder, scale sampling, reconstruction, or compaction took place. Zero calls in each planned 120-second arm. There is no new lower side, and these facts say nothing about other n11 packings or larger loops.

## Replay
From the paired research checkout root with pinned `local_replay`:
```sh
sh research_astra_solver/porthold11/replay.sh
```
Override the two arguments with the original race manifest and finalist CSV paths if they live elsewhere. Source CSV SHA256 `4454ebe90385d30117abd1e385a9198702fd8f24a658b7a6e766d9694c8ad4bb`; full manifest SHA256 `e76bb6389309f712b1bd8f2f638bb879da836c962fb18338129327bdf8822a4c`. Do not regenerate the timed historical manifest; the hashes refer to the committed data, not a new timed run.
