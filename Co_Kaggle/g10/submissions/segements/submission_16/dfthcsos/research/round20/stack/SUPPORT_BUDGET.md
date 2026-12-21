# Exact-support screening for the next compact designs

Use only on the **exact decoded physical support**, not small components rounded down for convenience. For the fixed FeMoCo target, the [Round 17 oracle](../../round17/structural/canonical-oracle.json) shows that even arbitrary signed values on optimally chosen ordered entries need at least **1,444,981 entries** at E2 ≤0.020 Ha.

Split packed orbital-pair labels into 76 physical diagonal labels D and 2,850 off-diagonal labels O. For a group with B orbitals, t allowed up to k+1 physical components and the rest up to k, the feature union touches at most d=min(76,Bk+t) D labels and o=min(2850,B*k*(k−1)/2+kt) O labels. Count D×D (76² entries) and the main O×O diagonal (2,850 entries) only once across all groups. The remaining entries for a group are bounded by 2do+o(o−1). Maximizing over the distribution of richer rows by an integer dynamic program also works when d or o saturates; no convexity assumption is needed.

| Shape (R/B) | Uniform support cap k | Max ordered entries at k | If none exceeds k+1, minimum number allowed k+1 | Minimum groups with those richer rows |
|---|---:|---:|---:|---:|
| 135/7 | 5 | 1,322,176 | 87 | 13 |
| 145/7 | 5 | 1,419,476 | 19 | 3 |
| 29/18 | 4 | 794,758 | 361 | 21 |
| 20/31 | 4 | 1,262,266 | 72 | 3 |
| 20/31 | 3 | 462,466 | Impossible even all at 4 | — |
| 22/27 | 4 | 1,124,158 | 139 | 6 |

For R135/B7, 86 richer rows allow at most 1,444,806 entries, versus 1,446,166 with 87. The lower limits are **necessary, not sufficient**. The formula overcounts entries shared by groups and ignores weights, rank constraints, and lookup bill. These limits say nothing about unconstrained denser models. In the narrow b8/J5 lane, try generators that put richer rows throughout the array, and check actual decoded support and the group-aware witness before spending on refits. For wide atlas improvements, adding genuinely new directions remains necessary; the already-tested 1,447-row pool cannot reach the chemistry gate.

Reproduce the table with `python support_budget.py` (standard library only). It checks the key thresholds with assertions. No fit or circuit verification was performed for this counting result.
