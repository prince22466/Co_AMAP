# 115 squares: changing row normals unlocks a fixture, not the long interior rows

**No score offer.** The best verified layouts held **101** in side 10.98, below the intact S13 count of **109** there. S13 already packs 101 in side 10.53553390593, so these layouts do not improve their own count either. The new finding is a finite neighborhood barrier: **every one of 378 two-row neighborhoods of the specific 101-square starting layout still tops out at 101**, even when connectivity is relaxed. This does not rule out changing three or more rows together, continuous states between tested settings, or other starting geometries.

## What changed

Each row is a dense contiguous train entered from its bank's side. Its normal root can move along the perpendicular to the bank's nominal rails; its local bearing can pivot about the displaced root. Each train then recomputes its clip to the box wall and can independently select its tangential phase and prefix length. This differs from a tangential slide on a fixed longitudinal rail. Nominal profiles 15°/−32° and 8°/−35° are different from the three earlier fixed-rail experiments, not reruns of ruled-out profiles. The row-selection model permits a jagged interface and requires ≥16 tiles per bank; mere overlap in longitudinal projection is used as a train connectivity heuristic, not as evidence of actual physical edge contact. Every reported arrangement was separately checked for pair and wall legality.

**Four-tile control.** Start with two two-tile trains at ±3° with insufficient inter-row spacing. Both arms can shift tangentially in every comparison. The normal-shift capacity is 2 with neither row movable, 3 with either alone, **4 with both**; the four-tile witness passes all three pinned v20 routes. The control demonstrates the mechanism, not a competitive n=4 score.

## Capacity gate before expansion

A row containing k tiles selects threshold nodes (row,1)…(row,k). Two cross-bank threshold nodes cannot both be selected if *every* combination of eligible normal/angle/phase states has a conflicting tile pair in those two prefixes. A disjoint matching of such threshold-node conflicts forces at least one unused node per matching edge. Therefore total threshold nodes minus matching size is a safe upper bound. This is a finite state-set bound, not a continuous-angle theorem. screen.py rechecks using strictly overlapping pairs only (margin <−1e−8).

The first proposed normal/bearing states (up to ±0.18 root, ±3° pivot and two tangential phases 0/0.48) give caps **112 and 110** for the two profiles. The corresponding *mobile* target searches were skipped. Their matched fixed-rail controls both yielded legal 101-tile layouts. On the first profile only, enlarging the state set to ±0.44 root motion or ±7° pivots with coupled ±0.31 root motion lets a long train change its far-end normal position by about one tile spacing. Its upper screen rose to **139**. Passing this loose bound is not an achievable 139- or 115-tile geometry. As a context preflight, a side-10.98/115 solution requires about 95.39% coverage, and the project aggregate angular chord bound needs at least 31 nonaxis tiles. Satisfying either condition is not sufficient.

## Actual bounded attempt and stop

The deep mixed-integer model reached its 12-second limit with **no incumbent and no displayed numeric dual bound**. This is not a proof of infeasibility and does not erase the existing 101-tile warm start. A separate bounded exchange solver directly used that legal start, retaining all states of frozen rows while up to two rows at a time selected compatible new lengths, root positions, angles and phases. Three sweeps of at most 145 candidate pairs gave 35 accepted population-neutral exchanges in the expanded-state arm versus 13 under fixed rails. Best count was 101 in both. The archived tie-break retained a genuine deep-state witness: three short trains (3,1,1 tiles) changed bearing and/or normal root; this is not just the unchanged starting layout.

**Exhaustive local audit.** From the original matched 101-tile seed, enumerate all C(28,2)=378 choices of two row groups, including currently inactive groups. For each discrete state of row A and prefix length k, compute the maximum compatible prefix of row B subject to this choice and every unchanged tile; cached first-collision depths make the maximization exact for this finite model. Connectivity and minimum-bank quotas are dropped in this audit, so it upper-bounds even that looser two-row move. All 378 maxima are 101. Of the 11 initially occupied rows with ≥4 tiles, **none** can individually change its normal root or bearing without shortening while all other rows remain fixed. This is the reason to stop this move neighborhood, not an assertion that the whole deep state set cannot reach 115.

## Replay

Set PYTHONPATH to the project’s pinned evaluator parent and existing seam, analytic, interlace, lattice and growth utility directories. Use OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.

    python check.py pairs
    python screen.py
    python fan.py gate

check.py verifies frozen layouts through the decimal, round-trip and default parser routes; the pairs option recomputes the finite neighborhood. screen.py regenerates matching receipts. Optional solvers write local outputs; use a scratch copy. No external tile coordinates or competition upload.

Independent replay matched all saved v20 routes, finite matching bounds and the complete two-row neighborhood audit.
