# n101: true separated chords around a diamond and small split interfaces

**No score offer.** This is an independent capacity diagnostic of own S13 n101 only. No n102 positions were read by this diagnostic or sent to its sealed search. The preserved real n101 control is four-route accepted at 10.535535097874506 after tiny numerical separation; it is not an improvement.

## Exact centered obstruction

The ideal tilt core is the fully tiled 5×5 square turned 45°, a diamond of world radius rho=5/sqrt(2). The other 76 squares are upright. Centering the diamond in a square of side L gives a vertical section with occupied half-length rho−|x−L/2| wherever positive. **Below and above are distinct free segments**; sum their individual floored lengths, not the floor of a merged fictitious interval.

Take ten vertical cuts x_i=i(1−eta), i=1,…,10. Every gap including walls is strictly less than one for sufficiently small eta, so every upright square can be assigned a strictly interior cut where it contributes a unit chord. At L0=7+rho, near-integer cuts give the individual caps 10,10,8,6,4,4,6,8,10,10, totaling 76. The horizontal computation is identical. The owned 76 upright units saturate both.

If L=L0−delta with 0<delta<.05, choose eta=delta/20. On left cuts i=2,…,5 each free segment length is 7−i−delta+i eta, just below the former integer. The right cuts preserve their previous floors and the three outer cuts do not touch the diamond. The caps become 10,8,6,4,2,4,6,8,10,10, totaling 68. Smaller centered boxes embed in one of these, so **L≥7+5/sqrt(2) is necessary for the perfectly centered rigid 45° diamond plus 76 upright squares**. This is a geometric statement about that family, not all n101.

## Translation and bent preflight

At L0−.005, adaptively enclose all possible centers of the exact 45° 5×5 diamond. Each translation cell contains a smaller guaranteed diamond, eroded by its allowed x/y motion. Calculate true free segments along selected vertical and horizontal strikes. An upright square strictly contains a strike intersection; assigning it to that point charges one unit in its vertical and horizontal free segments. An integer flow with one per marker bounds any simultaneous upright placement. A separate rational audit (rational lower radius checked by squaring, exact Decimal chord floors, exact integral min-cut) verifies expanded-box coverage of the entire allowed center square and every one of 168 leaves. At the slightly larger rational box 10.530533905982737 the maximum upper is 75. Thus **arbitrary global translation cannot save the intact diamond plus 76 upright squares at this target**.

Next form real split parallelogram-coordinate rectangles of 1+4 or 2+3 columns with five rows total. Prescribe relative slips ±.08, bends from 0 to .65°, and gaps up to .06 or automatic normal separation. Require each nominal unit core to be physically nonoverlapping. Each model allows additional independent ±.001 world translations and ±.018° piece turns; common eroded rectangles give necessary intervals for all such motion. In 270 guarded cases independent long-double polygon-edge chords gave caps between 64 and 68 upright units. No case preserves full 101 by upright refill. Four representative constructive upright-bank runs produce 82 true units at the test width, not 101. Their count is a finite physical lower witness, not a purported optimum. No arbitrary other split, rotation field, substantial shift, or changed bearing inventory is excluded.

## Replay

From the G9 project root with the pinned S13 and v20 evaluator:

    export PYTHONPATH="$PWD:$PWD/../.." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n101-chambers
    taskset -c 0,1 python -m autoresearch.temp8.dotty_1.ultra_101_chambers.chambers "$R"
    python -m autoresearch.temp8.dotty_1.ultra_101_chambers.audit "$R"

Primary report and independent audit are run/report.json and run/audit.json; four physical conditions and the safely transported S13 control have four parser receipts. Uses NumPy/SciPy/pandas, shared unit-square carrier and pinned scorer.

Parent replay reproduced all documented receipts and saved CSVs byte-for-byte. The archived reports and witnesses are in `../incumbent_pareto/n101-first-receipts.tar.gz` (archive paths relative to `autoresearch/temp8`).
