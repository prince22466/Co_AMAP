# Round 06: jointly fitted orbitals and alternative lookup architectures

**Verified best unchanged: 13.063731919×** vs Submission 14. See the [fully
verified candidate and receipts](../round04/README.md). Nothing in this
round was promoted as a submission or received an official score.

## Compact chemistry: promising real span, no valid factorization yet

The compact FeMoCo shape (18, 63, 23) now has a real, target-only orbital
dictionary whose unrestricted two-body projection error is **19.736 mHa**,
down from **221.696 mHa** before optimization. This crosses the **20 mHa**
screen, but the optimization projected out a *global* unrestricted
covariance; it did not learn a valid grouped factorization.

| Test on optimized orbitals | Two-body error floor |
|---|---:|
| Unrestricted real dictionary | 19.736 mHa |
| Original grouping, allowing signed coefficients without a rank cap | 64.491 mHa |
| Tested covariance-based regrouping, same relaxation | 233.106 mHa |
| Ordinary 7-bit angle rounding, even without grouping | 194.045 mHa |
| Ordinary 12-bit angle rounding, even without grouping | 25.989 mHa |

The useful next question is whether a fit optimized for grouped and
quantized orbitals can retain the real-span gain. None of these probes
rules out the shape as a whole. [Method and reproduction](SPAN_OPTIMIZE.md).

## Fixed chemistry: tested lookup alternatives did not help

The best tested shared decision DAG used 4,985 products per pass even
before enforcing scratch limits, versus 3,556 in the verified candidate.
The best of 368 width-feasible Boolean address cuts in a separate
product-by-output compiler used 4,280; exhaustive rank tests also ruled
out reducing the mixed products by a change of output basis alone for
its native cut. These are counts and a certificate within specific
architectures, not a general lookup lower bound or official scores.

[Methods and reproduction](LOOKUP_ARCHITECTURES.md)
