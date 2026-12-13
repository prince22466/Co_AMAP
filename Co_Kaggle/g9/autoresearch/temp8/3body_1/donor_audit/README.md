# Can an old accepted side earn another 0.005 by ordinary frames?

**No material discrepancy in the screened receipts.** Taking the best
recorded width even from *one* successful parser, allowing any ordinary
integer frames and omissions, and charging each target once gives less
than **2.284×10⁻¹²** nominal gain. This is a calculation on stored scalars,
not verified candidate bytes. No group was constructed, repacked or sent.

| Root menu (always includes the 1,000 S13 comparison scalars) | Distinct strictly favorable target scalars | Upper on sum |
|---|---:|---:|
| S13 only | 44 | 2.28257×10⁻¹² |
| Plus groups accepted on all three routes, worst route width | 52 | 2.28312×10⁻¹² |
| Plus every accepted route independently, most optimistic width | 59 | 2.28371×10⁻¹² |

The largest apparent width saving is a one-step arithmetic lift:
n908 at 30.605884508480621 plus one vs n969 at 31.605884508549366.
That is 6.8745×10⁻¹¹ of side, about 2.21×10⁻¹² of score before any
clearance. The next is n902→963 at 9.59×10⁻¹³ of side. These are **not**
claims that those donors or the hypothetical lifted bytes pass all three
parsers. For the matched records, the best *direct* favorable edge was
at n290: 4.84×10⁻¹⁴ of side using the worst of three good routes,
6.49×10⁻¹⁴ or less taking a single best route. None exceeded 10⁻⁹.

## Which records were counted?

The pinned input is `s13_scalar_spans_only.csv`, not pose files. The
root-level `baseline_exact.json` reports 559 accepted, 441 grid fallbacks,
zero rejections and 22.077132078057012 local v20. It is context, not an
extra experiment. We retain in-tree baseline/source receipts, synthetic
controls, duplicates and replay copies. Counts of records are *not*
counts of unique packings. We scan this frozen local snapshot, which
includes scratch copies not necessarily present in an exported PR.

| Tree under the research checkout | JSON/JSONL files incl. gzip | Files with matches |
|---|---:|---:|
| research_astra_solver | 391 | 224 |
| research_astra_solver63 | 86 | 23 |
| research_astra_construction | 488 | 183 |
| research_astra_construction63 | 28 | 0 |

Only direct three-key objects with decimal, raw or literal; round_trip;
and default were grouped. Each child must be a flat ≤400-character
metric object in the whitelist in `collect.py`. Three separately labeled
single records from channels111/final/s13.json are retained outside the
triples. Of 1,939 triples, 1,893 have three ok statuses, 18 two, 3 one
and 25 none. 5,721 successful route records give 114 represented counts,
111 with at least one all-ok triple.

* For 5,544 ok side-and-score entries (106 counts), infer n by rounding
  (side/(1+score))². Require a finite positive side and nonnegative score,
  1≤n≤1000 and inverse residual ≤10⁻⁸. All accepted routes of a triple
  must agree. Discard ambiguous IDs rather than assuming the directory
  names the output count. The ledger had zero unresolved accepted IDs.
* The remaining 177 ok side-only readings use reviewed source/fixture
  counts, by content-hash prefix and record ordinal in `collect.py`,
  or by explicit n label for the three singles. E.g. homometry123's
  11.53553 is for 122, and chambers127's 11.794996 is for 126. For the
  latter, a smaller horizontal projection alone is not the box side.
* Failed routes are not priced. A single ok route on a partial failure
  is used **only** by the optimistic arm. Missing receipts, loose numbers,
  candidate objectives, solver traces, unmatched schemas, untyped arrays,
  unverified pose archives and external records are outside this result.
  In particular the 28 JSON files without matching envelopes in the last
  tree do not certify absence of other results.

## How to price an offer without double counting

For n=k²+r, 0<r≤2k, a layout of side L in [k,k+1) lifts to
j²+r at L+j−k for j≥k: each new frame adds 2k+1 and increments k.
At that side the only relevant targets are j²+1 through j²+r, capped
at 1,000; all smaller counts already have a grid of side ≤j. Deletions
before a frame cannot increase this capacity. L≥k+1 cannot beat a grid
under ordinary framing, and perfect squares cannot gain. Every target
takes the lowest eligible side, including its original value. The
normalized positive savings are divided by a square root rounded DOWN
at 18 decimals, then rounded UP to 10⁻²⁵ before summing.

Sensitivity test only: even if one of the 559 subgrid roots were made
0.00512 narrower than its recorded S13 scalar, its greatest nominal
contribution over all such root choices would be <0.004999 (n65).
This does not test or authorize a new n65 trial; grid-fallback roots
are not in this sensitivity comparison.

## Separate earlier portfolio screen

The older local `portfolio.out` recorded 0 detected improvements among
3,952 groups in s1–s6, t6, t7 (1,000/59/388/389/440/558/559/559).
The code tests **normalized** gain >10⁻⁸, not raw side >10⁻⁸. This
was a floating geometric comparison, not a stored all-route replay.
Source SHA-256 b4d921b481f2ca6a89914412e677ee2b169223877dfbde57ca2070c4a09057e9;
output SHA-256 d0f172be22096db855e11a051073c535e0341943e497e858e007a5025a41fb4d.

**Conditional on that tolerance holding against the scalar table**, an
unseen favorable difference from a legacy group N costs at most
10⁻⁸√N of side. To offer at m with j=floor√m we must have
N≤min(1000,(j+1)²−1). Sum the resulting worst multiplier √(N/m)
once per nonsquare target, rounding numerator up and denominator down:
<994.787. Hence even adding this allowance to the most optimistic
receipt calculation gives **<0.000010**, not 0.005. This is not a
numerical-error guarantee for the older floating run or a bound on
cropping to a tighter box, changing layout, or future methods.

## Static replay

    sha256sum -c checksums.txt
    python -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json

`ledger.json.gz` stores only route sides/scores or failed nulls, optional
known counts, source paths and hashes, and the per-tree totals/digests.
Each file entry is [relative path, SHA-256, trailing singles count,
records]. Each record is [known n or null, first, round_trip, default].
Each ok route is [side, score or null]. `check.py` needs no raw source
files beyond the pinned scalar table and ledger. Optional extraction on
the identical frozen directory snapshot:
`python -B collect.py ../.. | cmp - ledger.json.gz` (same Python/zlib).
The extraction compares its flat ok metric-leaf coverage, excludes this
packet, and deserializes only whitelisted scalar leaves, not layouts.
