# Decimal export stress test for future offers

This check runs alongside the independent search and construction tasks.
Use 14 explicitly selected S13 layouts, including the high-leverage
donors and the largest reported-only leads. After exact Decimal
recentering, round centers and bearings to fixed decimal places, with
and without adding a uniform outward clearance to centers. Evaluate
each result through pinned v20. The coincident-square negative control
always rejects, including every tested padding case.

| Decimal places | No clearance accepted | Smallest tested clearance that passes 14/14 | Sum of score change over 14 |
| ---: | ---: | ---: | ---: |
| 8 | 0/14 | 1e-7 | +1.34323e-6 |
| 10 | 0/14 | 1e-9 | +1.33867e-8 |
| 12 | 0/14 | 1e-10 | +1.34059e-9 |
| 16 | 14/14 | none | 0 |

Fixed-decimal rounding is an artificial stress case, not a claim about
Kaggle or the existing pandas gates. The 14 were selected deliberately
and are not a representative sample; assess each actual offer on its
own bytes. Do not silently round delivered or submission CSVs. If a
downstream export requires rounding, rerun v20 and check the actual
score cost. No score or submission change.

    PYTHONPATH=local_replay python validation/precision_matrix.py s13.csv validation/precision_matrix_receipt.json

Add --detailed to emit every group/padding combination.
