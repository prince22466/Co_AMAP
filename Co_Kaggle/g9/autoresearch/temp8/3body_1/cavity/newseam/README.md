# Learn only the interface made by a new frame: no eligible real transfer

**No real target was fit and no score offer was created.** We examined 12 transitions between previously owned lower-count groups, arranged as two consecutive training transitions for each of six fresh targets. The procedure subtracts inherited core contacts before looking for contacts between *new* tiles and the *old* edge. Two chains exhibited recurring stagger patterns, but neither met the threshold for reliably distinguishing old and new identities on both transitions. These are failed *training-data gates*, not proofs that the targets cannot be packed better.

| Prospective target | Lower-count training chain | Confident old assignments, % | Old/new oblique near-contacts | Repeated eligible roles |
|---|---|---|---|---:|
| 499 | 376 → 415 → 456 | 87.77 / 69.16 | 18 / 2 | 0 |
| 632 | 491 → 536 → 583 | 89.61 / 100 | 14 / 1 | 0 |
| 500 | 377 → 416 → 457 | 84.88 / **80.05** | 19 / 35 | 2 |
| 585 | 450 → 493 → 538 | 80.89 / 64.30 | 1 / 31 | 0 |
| 582 | 447 → 490 → 535 | 65.32 / 93.27 | 17 / 3 | 0 |
| 542 | 413 → 454 → 497 | **77.24** / 97.80 | 26 / 14 | 3 |

**Why the near-misses differ.** At n500 the candidate roles were forward- and backward-staggered same-bearing oblique pairs. Only 4/19 and 31/35 of these transitions’ oblique edges have a confidently registered *old endpoint*. For n542 this was 21/26 and 13/14; there was also a repeating axial-to-oblique interface role. The identity of each *new* endpoint still depends on the global assignment. If investigating better correspondence later, n542 looks more credible locally; no such follow-up or threshold change was performed. At n632 core identity was reliable but the second transition had just one oblique interface contact. In this experiment “oblique” includes same-bearing tilted pairs: it means at least one tile is not axial, **not** necessarily a difference in the two tiles’ bearings. Contacts are near-contacts (SAT gap <0.012), not assertions of exact physical touching.

## Admission rules, fixed before examining real outcomes

1. **Establish label correspondence between lower counts.** Enumerate D4 alignments of the smaller packing and the four ordinary-frame corner positions. Rank 32 hypotheses by nearest-center/lattice-bearing mismatch; test six by injective Hungarian assignment and one bounded global median translation (≤0.16 per axis). No local deformation is used to establish identity. The unassigned larger-group labels propose the new frame. These are inferred correspondences, not historical tile IDs: the two S13 cases were independent packings.
2. **Remove the unchanged core.** Compare all old–old near-contacts in those mapped identities before/after; separately count lost old edges, new old–old edges, old–new edges and new–new edges. For example, n500's second transition retained **1,113** old–old edges, lost 154, created 108 other old–old edges, and had 90 old–new / 33 new–new contacts. Only old–new edges can train a frame rule. Physical SAT checks use both squares' normals.
3. **Reliability:** both transitions require RMS center mismatch ≤0.30; ≥83% confident old tiles (assigned center within 0.27 and at least 0.18 nearer than any other large-group tile); old-edge Jaccard ≥0.72; ≥73% of new tile centers within 1.50 of either growing wall. Require ≥5% of old tiles move >0.05, or at least three new nonaxial tiles with six changed old–old edges, to screen out mechanical integer-frame identities. Each transition must have ≥6 old–new oblique near-contacts.
4. **Transferable geometry:** label the new/old bearing classes, co-bearing vs mixed, normal direction and signed tangential shift relative to the growing wall (handedness canonicalized). For ≥2 identical roles, each transition must provide ≥2 old–new hits and ≥65% hit rate among its candidate pairs within 1.70 widths. Fit a target only if all criteria pass on the paired evidence. The target's own poses are not read by its screen; there were **zero** real optimizer calls.

## Controls and replay

- Two axial integer-grid growth steps recover 100% old-label confidence but have zero deformed old centers and zero oblique cross contacts: rejected.
- A uniformly tilted, alternating-handed grid has genuine new oblique contacts, 14 then 16; it yields just one repeated role: rejected. This is a useful near-negative, not a missing patch.
- A deliberately staggered grid adds a ±0.285 tangential offset on alternating columns **and** rows. Selected bearings change from 16° to 18° to 20° over the 49→64→81 counts. It has 14 then 16 old–new mixed-bearing near-contacts split equally between the two signed roles, with all old labels confidently matched and all new centers near the growing walls: admitted. All three archived true unit-square control geometries pass pinned v20 decimal, round-trip and default. These controls are not competitive layouts or target gains.

```sh
# From the G9 scratch/export checkout; one local worker.
d=research_astra_solver
sh "$d/newseam/run.sh" s13.csv "$d/newseam/replay" local_replay
```

`gate.py` performs registration and strict admission; `gates.json` records removed/core/interface counts, mappings, source IDs, identities, trial scalar targets and counted examples. `controls.json` and the three `control_panel_*.csv` contain synthetic gates and exact witnesses. `check.py` independently recomputes decisions from the frozen statistics and the pinned metric for the controls; `checks.json` stores its result. No target packing, benchmark change or upload.
