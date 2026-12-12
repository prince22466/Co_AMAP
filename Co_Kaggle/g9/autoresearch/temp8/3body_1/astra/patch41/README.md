# Blind bearing recovery worked; it did not yet add a square

**Result.** With the original tile IDs, exact centers and per-tile bearings hidden from the optimizer, two damaged versions of the same S13 n=41 packing were recovered in side **6.94334537** and **6.93799078**. The predeclared recovery gate was <6.98; all three pinned v20 parser routes accept both recoveries. Matched shuffled-bearing starts produced no legal refit within the same repair budget on either version. The original S13 side is **6.92669309**, so neither recovery is a score improvement.

A separate real transfer discarded all 26 nominal axis-tile positions and rebuilt them from scratch around the recovered tilted patches: **41** tiles in side 6.994997, or **38** after reflecting the minority patch. It did **not** produce the targeted 42 below the S13 grid fallback of 7. Both layouts passed the three pinned v20 parsers. No Kaggle upload or score offer.

## What was hidden and what was supplied?

The setup reads only the archive's count and x/y fields. It reflects/transposes the centers, applies a smooth nonrigid warp plus independent noise, then randomly permutes their order. Center displacement from the transformed clean layout: RMS 0.0659 and 0.0690 square widths, maxima 0.1109 and 0.1171. It writes only anonymous damaged x/y coordinates. Original per-tile bearings never enter the repair optimizer. The two distortions are repeats on **one known geometry**, not two independent packing problems.

The known population summary **is** supplied: 26 axis tiles and two tilted groups of sizes 10 and 5, with approximate unsigned bearings 36.42° and 31.57°. The method need not discover this palette or the counts. It must choose the signs and which anonymous tiles receive each bearing.

## Coherent versus shuffled

Translate the observed center extent into the reference box before using any wall-distance evidence; raw archive coordinates are not necessarily in a positive-coordinate frame. For four candidate sign pairs, solve a three-label assignment with exact label counts. Costs penalize wall/pair interpenetration at those centers and favor same-bearing neighbors whose displacement agrees with an axis or diagonal grid edge. The least-cost sign pair gives the coherent initialization. The paired comparison permutes that exact angle array over the **identical** damaged centers using a fixed independent seed. Both receive 500 iterations of center-and-angle relaxation, center/angle movement budgets 0.36/0.15, the same hard-separation LP refit, and pinned-v20 checking. The shuffled starts did not return legal fits from that algorithm; this is not an impossibility result for shuffled angles in general.

**Post-hoc only:** after the optimizer and transfer settings were frozen, a separate audit compared the inferred bearings (before continuous refinement) to the held-out true labels under the known input transforms. Both trials got all 41 within 0.5°; the worst error was **0.004221°**. Neither optimization script reads the audit output.

## Actual attempt: 42 below 7

Use the better legal reconstruction at seed 206. Have two mandatory tilted patches (10+5) translate independently by up to 0.615 along each axis and their members flex by up to 0.035 relative to that translation. **Discard** all other center coordinates. Refill the entire 6.995 box with optional axis tiles, using 49 clipped center cells of side 1, each with a continuous center and at most one axis tile. Occupancy, centers, patch shifts and near-pair separating directions are chosen jointly, not by inserting one tile against a frozen packing. In a separate prescribed variation, reflect the entire five-tile patch and its bearings before retiling, creating a different interface. In each variation the matched shuffle has the same 41 starting centers and bearing histogram before deciding which 15 form the required groups; it receives the same solver/time budget and two group-shift variables.

| Real transfer | Coherent | Shuffled |
|---|---|---|
| Rebuilt exterior, 42 seconds each | 41 legal; 26 newly placed axis tiles | Numerical infeasibility for specified group constraints |
| Reflected minority patch, 32 seconds each | 38 legal; 23 newly placed axis tiles | Numerical infeasibility for specified group constraints |

Both coherent solves timed out. Their raw solver bounds (54 and 49) are loose, even above the simple area ceiling of 48. Nothing here excludes 42. Coupling distant members of a shuffled group to one displacement is restrictive, so distinguish this real-transfer comparison from the matched blind repair comparison above.

## Replay

Set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, and put `Co_Kaggle/g9` and this draft’s `3body_1/seam` directory on PYTHONPATH. Measured with NumPy and SciPy 1.17.0. In an empty scratch working directory:

    python /path/to/make_blind.py /path/to/s13.csv 91 206
    python /path/to/gate.py 91
    python /path/to/gate.py 206
    python /path/to/transfer.py 206 0 42
    python /path/to/transfer.py 206 1 42
    python /path/to/transfer.py 206 0 32 1
    python /path/to/transfer.py 206 1 32 1
    python /path/to/posthoc.py /path/to/s13.csv

The first command only produces damaged inputs; the gate and transfer commands do not take or read the original archive. Run the final audit only after the experiments. receipt.json records the anonymous input hashes, unrounded per-route verification, statuses and group shifts. Time-limited solver incumbents can differ by platform.
