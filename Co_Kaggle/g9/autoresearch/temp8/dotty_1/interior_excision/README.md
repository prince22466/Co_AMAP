# Inward strip excision from admitted S13 material

**No score gain and no qualified starting layout.** The [T-287 registry account](https://squaremath.org/result/t-287.html) describes an internal unit-wide horizontal/vertical deletion followed by closing and numerical refitting. This run used the idea only. It did not download external poses or run the follow-up fitter. All starting layouts were from the pinned S13 CSV.

We tested 192 distinct S13 donors at three widths each (576 matched cases). Axis events come from actual square extrema, not from center ownership; each closed strip retains only complete original tiles. Opposite sides translate together. Any two surviving tiles either share the same rigid quadrant or have a separating line along one of the closed seams. The paired phase oracle maximizes the joint retained count at each tested width, requiring all four quadrants nonempty. Controls use the same donor and allowed width: independent optimal axis retention and the exact best axis-aligned translated outer crop. The latter is not forced to use exposed outer walls. None of these phase maxima bounds other widths, tilts, or flexible post-cut motions.

- Joint improves on independent selection in **148/576**, ties in 425, and trails in 3 due to the all-quadrant requirement. It improves on outer cropping in **102/576**, ties in 112, and trails in 362.
- Source n296 demonstrates the paired benefit: **236** joined vs **234** from either control within the same ceiling 16.7071067812. Source n226 demonstrates the largest outer comparison **189** vs **170**, but independent selection also yields 189. Both outcomes are already beaten by S13 for their actual returned counts.
- The largest verified joint case saves **935 at 31.2950401627** from n999. The same donor/ceiling yields **938 at 31.1035062732** by outer cropping. The highest exact independent count is 933 from n996. Count is a geometric audit, not a gain over the incumbent at that count.
- From the admitted n182 source, the unit-cut ceiling is 12.9709164362. The safe joint cut holds 138 before refill; literal fixed-pose reentry saves **140 at 12.9709134362**, versus 139 independent and 139 outer. It misses n156 by **16**. Under the looser 12.99995 ceiling, joint finishes at 154 versus outer 155, and those widths still do not beat S13 n156.
- Reentry was bounded to 16 selected cases × 3 arms. It tested 169,649 whole-square poses, 736 cleared the fixed base, and at most two mutually compatible full units were added. Zero actual destination, zero actionable ≤2-deficit gates; no fit launched.

The synthetic spaced cross assembles 36 units after either inward cut, versus 25 in the same allowed outer box; the ordinary grid control ties at 36. These controls demonstrate physical cut/rejoin plumbing only. All archived material examples pass the pinned Decimal, Python repr, pandas round-trip, and pandas default routes. Main finite screen is larger than needed for review; the compact receipt retains the controlling counts, witnesses, and exact independent checks.

Replay from `Co_Kaggle/g9`:
```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m autoresearch.common.score_official submission_13.csv --output-dir /tmp/g9-pinned-baseline --workers 2
D=/tmp/interior-excision-replay
python -m autoresearch.temp8.dotty_1.interior_excision.cut submission_13.csv /tmp/g9-pinned-baseline/submission_details.csv "$D"
python -m autoresearch.temp8.dotty_1.interior_excision.checks submission_13.csv "$D" /tmp/interior-excision-compact.json
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
diff -qr --exclude=receipt.json autoresearch/temp8/dotty_1/interior_excision/final "$D"
```

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xzf autoresearch/temp8/dotty_1/check_0713/strip-evidence.tar.gz -C autoresearch/temp8`. Archive SHA-256 `cd73f9446d31745551989696533e8f931c91135c1752fb4aed9707f8c6f5382e`. The full strip scan receipt is regenerated rather than stored; digest is pinned in the compact `outcome.json`.
