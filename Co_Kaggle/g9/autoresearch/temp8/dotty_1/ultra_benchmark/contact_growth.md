# Blind n53 constructive contact growth

**No gate pass or score change.** Sealed scalar S13 n53 side **7.82287565553**, grid **8.0**, preregistered 90% recovery threshold **7.840588089976999**. The executable never reads packing coordinates. The benchmark needed a full, verified 53-square witness; both arms stopped at 49.

## Method and planted gate

From a 3–5-square jammed starter (axis elbow, analytic pinwheel, tilted square block, or a short tilted bar), generate candidate next unit squares where two support lines intersect. Lines come from box walls and signed separating supports against the retained squares, for eight fixed candidate angles. Each node branches across legal additions. The treatment can also introduce one square whose overlap mask covers one or two old squares, delete those squares, and prioritize legal branches until the vacancy debt is repaid at parent count +1. It reserves a slot for exact axis-aligned corner replacements so they do not get crowded out by existing-contact-rich candidates. States are legal, full unit-size throughout, with finite beam, angular and query budgets. The comparator only branches on legal additions using the same number of bank expansions.

The unblocked three-corner n5 control constructs five at exact side **2.70999968** in both arms. With a fourth blocking tile, add-only stops at four; after correcting omissions exposed only by that planted fixture, cut/regrow constructs five at the same exact side and closes a parent+1 branch. Two earlier failed positive-control receipts were saved; n53 did not run until the corrected gate passed. No target coordinates or results informed the control fixes.

## Real n53 result

Eight matched starts × 112 bank expansions per arm, exactly **896** per arm. The addition-only arm tested **50,853,384** distinct-within-bank contact sites, and the regrow arm **51,945,703**. The latter proposed **557** cut branches, **43** of which closed a parent+1 debt somewhere in the search. It increased one matched starter's best count from 44 to 45; the other seven matched counts tied. Both arms' best exact witness is the same 49-square axis grid at **7.00000096**. That is a diagnostic at count 49, not a result at count 53. All 16 real trial winners and four planted outputs passed direct decimal, pandas round-trip, and pandas default-resave routes of pinned Kaggle v20. No n53 final polish, incumbent refinement, or transfer. This is a finite generator/beam negative, not an arbitrary-placement upper bound.

## Reproduce

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.ultra_benchmark.contact_growth contact_growth
```

Sources: `contact_growth.cpp`, `contact_growth.py`. Output: preregistration, `contact_growth/receipt.json` (SHA-256 `effe85ff66d1b6239650c6fa7758fa2671bbcb16dfc5dba9af84e95393d8f6d0`), and representative CSVs. The two best real partial CSVs are byte-identical with hash `02cabfd0ca2eb17b58fa81444cf9ae42e1bb33e82541793c39db5bdf31e059e9`. The obstructed regrow control CSV hashes to `dc386f961a9072a855e5385deb2bdb943b03a6c7c910e22eb5b044e49521dd30`. All saved bytes rechecked separately in three parser routes. None are offers. No external coordinates or Kaggle action.
