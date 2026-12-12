# n86 fixed-exterior cavity preflight

**Stop: no qualifying precursor and no S13 score gain.** Owned n86's exact source side is 9.8205354074967484. The material wall was set to 9.815535407. No pose fitter, candidate submission, imported coordinates, or new count reservation.

| Source / wall phase | High-load | Low-load | Wall-clamp |
| --- | ---: | ---: | ---: |
| n86 / 0 | 74 | 70 | 68 |
| n86 / 1 | 75 | 73 | 68 |
| n87 / 0 | 73 | 68 | 67 |
| n87 / 1 | 73 | 68 | 67 |

All model endpoints fit the target box numerically before serialization. All 12 endpoint CSVs verify exactly at approximately 9.815535807776769 after the necessary 5e-8 outward center factor for stored-byte robustness. The best actual endpoint, `run/case86_1_high_best_75.csv`, keeps 64 original exterior units and all 11 new patch poses differ from every released pose by more than 0.02 in center or 3° in folded bearing. Its explicit polygon chord maxima are 9.6359771241 and 9.5106637244 before serialization. It is still ten whole units short of the n85 precursor base and eleven short of n86. No 86th-unit precursor or fitter was launched.

The target box registration solves wall-coordinate interval existence before any patch choices. The centered phase forces 32 removals; each chosen offset instead forces 17. Both opposite registrations per source preserve a legally wall-contained exterior; next release 5 (n86) or 6 (n87) contact-neighbor units by measured near-contact/mixed-bearing load, against a low-load choice with the same size, mandatory removals, and generation budget. The wall-clamp control shares the high-load exterior but only clamps old centers. Nonrigid insertion uses independently chosen literal full-unit poses from the physical fixed-bearing Minkowski free-center arrangements, projecting each old cage center onto true boundary segments at the stated angles, then explores a bounded finite set of pairwise SAT-compatible position combinations. It does not impose a common patch transform or optimize continuous poses. Newly reproduced coordinates are not S13 replacements at their smaller counts.

Counting one placement per nonempty precomputed cage without any mutual conflict gives finite bank ceilings of n80 (n86) and n78 (n87) for the strong arms. These are not upper bounds on unrestricted fixed-exterior completion, wider angle/center banks, or n86 generally. Freeing high-load material recovers more actual units than controls, but the residual capacity gap is too large to justify fitting. Independent four-route verification covers 14 CSVs (12 endpoints, 2 unchanged warm source controls), with the original n86 raw-pandas failure explicitly preserved in `receipt.json`; center-guards change transport, not physical geometry during search.

Replay from `Co_Kaggle/g9` (Debian `libgeos_c.so.1`, Python NumPy/SciPy/pandas, project v20 evaluator; two worker processes):

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m autoresearch.temp8.dotty_1.n86_cavity.cavity submission_13.csv /tmp/n86-cavity-replay
python -m autoresearch.temp8.dotty_1.target318.witness_audit /tmp/n86-cavity-replay
diff -qr autoresearch/temp8/dotty_1/n86_cavity/run /tmp/n86-cavity-replay
```

## Archived evidence

From the `Co_Kaggle/g9` directory, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xzf autoresearch/temp8/dotty_1/check_0613/n86-evidence.tar.gz -C autoresearch/temp8`. Archive SHA-256: `7657d9f8b9378b519926005b7defe1e2182c911ebe50d9ea592050b94ed19892`.
