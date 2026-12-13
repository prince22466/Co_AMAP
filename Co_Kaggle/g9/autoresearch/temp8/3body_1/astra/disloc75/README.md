# 75 squares: free-moving dislocation defects break the old locks but do not pack densely

**No score offer.** S13 already packs 71 into 8.94407155757 and uses grid side 9 at 75. In a target box of side 8.98, our 75-tile dislocation starts ultimately underperformed the matched controls. This rejects the two tested seed fields, not every dislocation or packing.

| Two paired starts | Best legal enclosing side, all 75 (lower better) | Legal subset in 8.98 (higher better) |
|---|---:|---:|
| Diagonal defects | 9.944135344 | 65 |
| Same vacancies and bearings, no center slip | 9.766917308 | 64 |
| Offset defects | 10.763933185 | 62 |
| Same vacancies and bearings, no center slip | 9.577984739 | 65 |

All eight reported real geometries passed decimal, round-trip and default pinned v20 routes. The diagnostic 8.98 subsets do not improve their own counts: S13 grid fallback is 8 at 62 and 64; S13’s n=65 side is 8.53553390593. The subset MILPs were limited to six seconds each, reporting numeric bounds 71–72 and incumbents 62–65; this is not global infeasibility.

## What moved

Start with 81 sites of a 9×9 crystal. For two or three prescribed pairs of interior defect cores a,b, compute wrapped phase arg((z−a)/(z−b))/(2π). Multiplying by a vector gives opposite translational slips across a finite, localized branch cut. Summing phases transforms the center field; a bounded nonlinear phase response creates mixed local grain bearings. A temporary spring system rounds local near-neighbor increments in those bearings and fits the continuous centers. Links can disappear or be reassigned across the cut. This is a geometric seed heuristic, not a physical crystal constitutive law. The scalar field’s opposite local winding numbers are exact in the underlying analytic construction; vectors are tunable displacements, not crystallographically quantized.

An integer vacancy selector retains 75, with six holes in different original rows and columns; it minimizes initial wall and collision costs subject to the aggregate angular screen. The matched no-slip arm keeps exactly the same six vacancies and per-site bearings, but starts centers on the ordinary grid. These are not small jitters: over retained sites, average (RMS) initial center displacement after the temporary embedding was 0.7501 / 0.7875 in the diagonal/offset fields. Fifteen of 122 / seventeen of 120 old neighboring pairs had a raw *relative* slip over 0.7.

Once the fit begins the slips, edge springs, interfaces and domain assignments are discarded. Initial continuation retains strong prior angles; a second matched phase frees every individual bearing and center, penalizing only pair overlaps, walls, excessive aggregate angular load and a small regularizer. Candidate separating faces are redetermined on each geometry optimization evaluation. The final LP fixes the chosen faces and moves centers again; no fixed seam or external donor pose is used.

## Gates and interpretation

* **Necessary preflight.** 75/8.98²≈93.01% area. The generic translated integer lattice gives ≥11 nonaxis tiles (75−64). Stronger: take h=8.98/9+1e−8. For one tile with c=max(|cos a|,|sin a|), s=min(...), w=c+s, a translated set of parallel lines of spacing h has minimum summed chord per tile f=min(1/c,(w−h)/(cs)); use 1 at axis orientation. The existing project necessary score screen is sum f≤8·8.98=71.84. A single tilted tile can reduce the axis value by at most about 0.16713, so ≥19 tilted tiles are needed. Both actual selected angle populations passed the full constraint: 66.11408 and 63.11133, with 71 and 75 at ≥3°. They are substantially more tilted than the lower bound alone demands.
* **Calibrations.** The two-core scalar phase on closed loops surrounding the first, second or neither core gives winding +1, −1 and 0. A separate physical positive control starts with a 3×3 quincunx and a short local dipole (no optimized poses). Allowing centers and bearings to move recovers five nonoverlapping squares at **2.7092289882**, below 2.72 under all three verifier routes. This is not a new n=5 score.
* **Rows and columns.** A row/column of nine tiles necessarily rejects 8.98 if its nine intervals of offsets giving a chord at least 8.98/9+1e−8 intersect with positive width. The no-slip inputs preserve six such original locks each. Both slip inputs release **all six**. That does not prove a global 8.98 fit, nor that all new possible nine-member sets are released.
* **Actual transfer.** The early strongly angle-retaining continuations yielded no verified 75-tile fit at caps up to 9.95. The fully mobile second stage also missed both strict caps 8.98 and 8.99999999, but yielded the larger legal diagnostic sides in the table. The worst offset-slip case still passed the aggregate angular screen (64.83741) and all six original line groups were still unblocked in its legal arrangement. Precisely clearing those two obstructions failed to control the rest of the geometry. These are necessary tests, not sufficient search objectives. Stop this construction rather than scaling the same strain field.

## Replay

Set PYTHONPATH to the project’s pinned evaluator parent and existing seam, analytic, interlace, lattice and growth utility directories, with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.

    python check.py
    python experiment.py gate

Optional fresh solver runs in a scratch copy: python experiment.py diagonal ; python subset.py diagonal_dipole. The wall-clock-bounded subset solver may return other incumbents; check.py uses frozen poses. All pose CSVs are x,y,angle_radians. No external tile coordinates, remote changes or paid compute.

Independent replay matched all eight saved geometries, the preflight and the separate five-tile calibration.
