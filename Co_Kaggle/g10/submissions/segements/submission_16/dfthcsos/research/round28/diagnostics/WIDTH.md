# R28: spend less on channels to retain a wider orbital dictionary

The B69/C28 geometry reaches 0.127127357 Ha in the 20-visit matched R28
adaptation. However, B69 crosses the B64 state-preparation workspace cliff:
the unchanged scorer charges **Q410** for the tested R33/B69/C28 layout,
versus **Q391** for the verified-lookup B63/C28. The same wider lookup
is 11,069 T/pass and cannot afford normalization above **56.0313540**
at the 4.851791× rung if C28 is retained. The ~19-qubit increase is in the
scored stack; ANGLE peak stays Q122. This is a different cost from ANGLE
routing and cannot be fixed by moving a few switches in the lookup.

Matched same-width cap test: same actual words, whole geometry and J5 lookup;
same exact five PSD refit sweeps from the incumbent coefficients, with only
the rank ceiling per group changed.

| C | exact E2 Ha | T×Q | Maximum effective normalization at the rung |
|---:|---:|---:|---:|
| 18 | 0.140855441 | 11,583,698 | 59.70639 |
| 20 | 0.134380459 | 11,729,302 | 58.96521 |
| 24 | 0.128571943 | 12,021,737 | 57.53085 |
| 26 | 0.127527638 | 12,197,500 | 56.70185 |
| 28 | 0.126863767 | 12,343,460 | 56.03135 |

C24 is the knee among these tested shapes: its E2 is just 0.001708 Ha higher
than C28, while T×Q drops 2.61%. Since this changes coefficients, physical
normalization and E1 are not assumed equal. The lookup word table in this
screen kept the old 76 one-body words; E1 refinement changes those words and
requires re-emission and re-pricing. The E2 term still fails 0.020 Ha across
all these diagnostics.

Source: B69 adapted chart SHA
`307a2ecae0ca5aae41fe5de12de138f56609844a3123a8fac556547fe921bff9`,
see [width construction](../fresh/README.md).
Use the same R28 [oriented compiler](../fresh/oriented_pages.py) and same
unmodified organizer verifier.

```sh
python oriented_pages.py "$B69_ADAPTED" "$OUT/B69-price" --J 5
python price_width_channels.py "$S14" "$B69_ADAPTED" "$OUT/B69-price/receipt.json" "$OUT/caps" --caps 18 20 24 26 28
```

[Same-table ANGLE estimate](b69-adapt-static.json) · [Matched cap audit](b69-channel-refit.json).
