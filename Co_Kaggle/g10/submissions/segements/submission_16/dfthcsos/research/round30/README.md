# Round 30: overlapping geometry and reusable dense ANGLE banks

**The verified score remains 1.851791×.** The [unchanged-verifier R19 receipt](../round19/full/nineteenth-official.json)
is 1,812.083142M on the fixed FeMoCo segment, against Submission 14 at
3,355.599588M. The requested additive +3 rung is **4.851791×** and
**691.620777M**; the final **30×** cap is **111.853320M**.
The unchanged one- and two-body thresholds are each **0.020 Ha**.
No result below is a new complete official acceptance.

## Near-term rung: exact physics and emitted resources

| Candidate | Exact E1 Ha | Exact E2 Ha | Pre-rejection cost | Exact isolated lookup checks |
|---|---:|---:|---:|---:|
| R29 B69/C24 | 0.018825 | 0.112000 | 673.139M | 491,520 |
| B69 six-group, disjoint | 0.018843 | 0.108774 | 673.722M | 491,520 |
| **B69 six-group, overlapping** | **0.019372** | **0.105446** | **672.811M** | **491,520** |
| R36/B64/C22, lost-channel migration and targeted bridging | 0.018765 | 0.121390 | 674.065M | 491,520 |

Overlapping groups are **5.85%** lower E2 than R29, and **2.89%**
lower than the matching locked refit. The overlapping pass treats all 33 groups
and revisits nine. All seven equal-budget comparisons favored the true
residual path over the outside-span-amplified proposal, so keep the
overlap schedule, not the amplification. With these exact words,
allowing unrestricted couplings still leaves a **0.031076144 Ha**
union floor; the independent joint group cut tightens this to
**0.049030598 Ha**. A fixed-word coefficient-only fit cannot pass
on this chart. Use different rows and group relationships.

[Matched fit and overlap source](profile/README.md) ·
[Exact overlap chemistry and gates](root/overlap/README.md) ·
[Independent R36 build and controls](fresh/README.md).

The narrower R36/B64/C22 shape is independently resource-feasible but is
not the chemistry leader. Cross-group native-row redistribution at
R60/B38/C16 lowered its own fixed-span floor 38% to **0.09774 Ha**;
three exact PSD fits still left **1.62443 Ha**. Retaining full native
cohorts at R38/B60 rather than pruning inside cohorts also leaves
a floor of **0.10027 Ha**. These are tested ray-set obstructions, not
no-go results on shapes or on all native initializations.
[Native-shape controls](native/README.md).

## Final 30× layout: programs are cheaper, chemistry is not recovered

* Two dedicated exact b5 affine decoders pass **73,728** isolated lookup
  checks each. They use **1,116** and **1,215 T/pass** for a global
  512-ray program and a 16-center piecewise program. At hypothetical
  λeff=52, measured T×Q translates to **107.547M** and **111.449M**,
  both below the 30× arithmetic cap. Their relaxed span floors are
  **8.160 Ha** and **7.692 Ha**: neither bank is fit for chemistry,
  and no physical λ=52 or 30× score is claimed.
* Price-constrained whole-edge precision / fixed-basis residual trials
  did not improve chemistry. Physical-orbit-preserving inactive-angle
  completion did save **26 T/pass** on the exact R27 underlying chart,
  with no E2 change. Do not equate wider sparse support with a useful
  grouped PSD fit. Costs depend on the exact table, not a blanket
  canonicalization rule.

[Dense exact decoders and rank controls](compact/README.md) ·
[Independent asymmetric-precision, support, and exact inactive-angle controls](alternate/README.md).

## Stop and continue decisions

A shared orbital coordinate rotation made only a 0.13% matched
improvement; tensor symmetry errors give distinct diagnostics but
balanced splitting did not beat direct E2 in the matched b7 audition.
A same-table normalization certificate leaves at most 4.19% additional
cost reduction on the R29 chart, with E2 held. Don't repeat that rotation,
native pruning, or either compact bank as a route to the rung. The
near-term lane should recycle low-leverage rows using target-complement
proposals and jointly refit the groups they couple, rather than only
reweighting the existing objective. The 30× lane should reuse the
dedicated compiler with a richer, molecule-targeted decoder geometry
and reject uninformative banks on the signed span witness before fitting.
[Independent orbital and normalization controls](root/ORBIT.md).
