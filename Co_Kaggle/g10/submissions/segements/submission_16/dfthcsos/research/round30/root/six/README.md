# R30 six-group FeMoCo candidate: exact word and circuit audit

Starting from the R29 B69/C24 chart, shared projected coefficient solves
and exact lattice acceptance across up to six moving groups yield
**0.108773925 Ha** two-body error, versus **0.111773034 Ha** for matched
frozen geometry, and **0.112000377 Ha** in the R29 qualified candidate.
The unchanged two-body gate is **0.020 Ha**. A fixed-chart cut combining
both missing span directions and forbidden cross-group interactions
gives **0.050663060 Ha**; dropping all group constraints still gives
**0.032094596 Ha**. There is no coefficient-only route to the gate on
these exact words.

The actual emitted J5 ANGLE family passes **491,520** independent
dirty-register, padded-address, XOR and undo checks. It uses
**11,135 T/pass**, **29,525 total T**, peak ANGLE **Q122**, and **Q409**
scored. One-body polishing passes at **0.018842514 Ha**, with all 2,277
two-body word rows unchanged. After the same-lookup channel rotation,
the raw normalization is 331.145418, gap 4.733704 Ha, effective
normalization 55.791402 and measured pre-rejection cost **673.721625M**.
That is **4.980692× conditional**, 2.59% under the **691.620777M**
next-round budget; the minimum chemistry gate still fails. We therefore
did not run the expensive complete official verifier. Verified best
remains **1.851791×**, from R19.

[Exact lookup](lookup.json) · [One-body short trace and audit](polish.json) ·
[Frozen two-body and circuit hashes](invariants.json) ·
[Lossless channel rotation](rotation.json) · [Cross-checked gate card](decision.json) ·
[Four-cut witness](multicut.json).

Reproduce using the [six-group profile and normalized input](../../profile/README.md)
and [physical qualification driver](../qualify_profile.sh). The driver
uses the R26 normalize_light.py, R29 qualify_wide.sh and R29
orthogonal_lcu.py recipes on the unchanged FeMoCo data.
