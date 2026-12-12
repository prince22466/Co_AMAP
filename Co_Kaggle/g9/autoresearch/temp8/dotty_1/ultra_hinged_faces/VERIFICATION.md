# Legal face-junction moves and guarded facet birth

**No score offer.** Two adjacent separating faces meet at a vertex of the pair's Minkowski obstacle. LP translations take the whole layout to the shared vertex while retaining the original signed support constraints. A second LP uses the new support face. With fixed bearings and the same linear constraints, every segment between accepted endpoints is feasible. A pre-bought clearance of sqrt(1/2) times the angular change gives a separate safe rotation when an original pair was aligned. Matched low-dual edges have similar required relative motion.

The three-square analytical control switches a separating face and admits verified side 2 in place of side 3. In the actual layouts: n65 had 4 guided and 4 matched fixed hinges, but no verified endpoint needed the new face; n71 had 6 and 7, with one endpoint per arm truly breaking the old face. Born facets additionally broke old faces in 3 guided and 2 matched n71 cases. Independent audit checks 524 saved three-route witnesses and the signed guards of the certified paths. The subsequent general nonlinear attempts with violated constraints are not packings. Angle-coordinate LP polishing preserves the changed branch: best guided n71 8.9451660604, best matched **8.9449410262**, both above the incumbent **8.9440715576**. Restoring exact linear separation at the proposed nonlinear bearings, then tightening both best starts while preserving the break, brings the independently verified best endpoint to **8.944099647915845**, 0.00002809034552 wider than S13. It still is not an offer.

Both fixed-hinge and birth receipts were independently reproduced byte-for-byte. The saved control and new-facet witnesses were separately verified through both pandas serializations. No general packing bound or transfer claim.

From `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p faces_run
python -m autoresearch.temp8.dotty_1.ultra_hinged_faces.hardhinge faces_run/receipt.json --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_hinged_faces.birth faces_run/birth.json --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_hinged_faces.audit faces_run --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_hinged_faces.angle_lp faces_run/birth.json faces_run/angle_lp.json --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_hinged_faces.nonlinear faces_run/birth.json faces_run/nonlinear_repair.json --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_hinged_faces.tighten faces_run --baseline submissions/submission_13.csv
```

Stored compact results omit large coordinate arrays. The preceding commands regenerate the full receipts; representative legal fixtures are included.

On the best stored final CSV, the independently recomputed gap on the old signed face is −0.000007477. The face is still inadequate; the exact candidate has not reverted to its original separating choice.
