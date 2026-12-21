# Round 28: wider dictionary, fewer channels, 12.87% lower E2

**Result: new joint chemistry/resource diagnostic, not a verified score.**
The B69/C24 physical chart gives **E1 0.019305439 Ha** (passes), **E2
0.128571943 Ha** (fails), and all **491,520** dirty/padded XOR/undo checks pass.
The actual emitted lookup and unmodified resource API give **11,070 T/pass,
29,395 total T, ANGLE peak Q122, scored Q409**, effective normalization
**57.441148077**, and **690.589362M** arithmetic cost. This is equivalent to
**4.859037× before E2 rejection**, inside the 691.620777M budget by 1.031415M
(only 0.149%). The accepted best remains **1.851791×**; round target remains
**4.851791×** and final target **30×**. No Kaggle submission or changes to the
reference, gates, or verifier.

[**Best exact physical audit**](width/README.md) ·
[Exact emitted lookup and word receipt](width/exact.json) ·
[Matched width/channel trade](diagnostics/WIDTH.md)

| Comparison | E2 (Ha) | What the comparison establishes |
|---|---:|---|
| R27 exact joint starting point | 0.147566154 | Pinned accepted-input diagnostic with E1 passing |
| R28 B59 115-step profile / matched frozen | 0.141507531 / 0.147414603 | Exact matched geometry win; E1 independently passes at 0.017466314, exact 583.783M |
| R28 B59 paired refinement / matched frozen | 0.137046243 / 0.141252377 | A larger block of joint profiled motion helps; no new final E1/cost audit on this arm |
| R28 B63 adapted / matched complementary frozen | 0.135822183 / 0.138842905 | Width plus geometry helps; E1 0.017054315 and exact 629.146M, leaves 9.03% resource headroom |
| R28 B63 four-pair follow-up / matched frozen | 0.134743212 / 0.135622155 | Small independent gain; union floor marginally worsens; no final resource repricing |
| R28 B64 adapted / matched fixed | 0.134009252 / 0.137313931 | Width geometry result, not a polished physical score |
| R28 B69/C28 adapted / matched fixed | 0.127127357 / 0.131347773 | Geometry-only lower E2, but the tested short C28 E1 attempts missed the gate within cost |
| **R28 B69/C24 joint audit** | **0.128571943** | Best R28 E2 with E1 passing, measured resource budget, and exact lookup replay |

## What changes the next search

1. **Spend channel margin on orbital geometry.** On the exact same B69 word
   table, C24 versus C28 gives up 0.001708 Ha E2 after five matched sweeps,
   but lowers T×Q by 2.61%. C24 then passed E1 within the measured resource
   cap. The equal-chemistry B64→B65 control isolates a preparation-cost
   discontinuity (670.526M→710.165M at B63's measured lambda). Just
   reshuffling upper lookup wires is not a solution to that discontinuity.
2. **Move many groups, not just coefficients or a few rows.** On the R27
   chart, removing the C28 rank cap after equal work improved E2 by only
   0.000545 Ha. The separate multiple-cut bound is 0.059912 Ha on the new
   B69 geometry and the relaxed extension quota is 59 new ideal directions.
   A future test should move a cohort spanning that support, and should
   track both the union and the missing group interactions. Use B69/C24 as
   the cost-constrained anchor and the lower-cost B63 chart as a
   complementary development seed. Do not equate lower relaxed floor with
   actual lower grouped error.
3. **Do not scale the tested low-bit sparse family as-is.** The fresh start
   with nonlocal coupling and positive Ritz seed improved the b3 R20 chart
   to 2.067629 Ha and can emit a 1,037-T/pass lookup, but is much worse
   than the existing b5 chemistry and far from 0.020 Ha. The eight-label
   support certificate applies to that narrow class only, not to all
   compact or dense orbital families.

[Width, boundary and B63 receipts](fresh/README.md) ·
[Paired-profile algorithms and controls](profile/README.md) ·
[Same-width physical audit](metric/README.md) ·
[Independent structural bounds](diagnostics/DIAGNOSTICS.md) ·
[Low-bit rebuild and checks](compact/README.md).

Pinned previous head: `0f0aea07039a68d057d77a721fba441d27491ce7`.
The original FeMoCo FCIDUMP digest, fixed symmetry and beta, and Submission
14 cost reference remain unchanged.
