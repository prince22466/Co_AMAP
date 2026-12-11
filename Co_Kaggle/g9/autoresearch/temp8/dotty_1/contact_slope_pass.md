# Temp 8: paired contact-slope screen of legal incumbents

Can simultaneous center and angle changes shorten already feasible S13 layouts? At 66 accepted sizes up to 160 (excluding 3body_1 benchmark cases n=28, 65, 106 and 155), matched LPs compared fixed and free angles. Each started with certified baseline input and tiny numerical clearance. On each pair's current separating face, all four vertices of the other square must remain beyond the face. Using four inequalities avoids differentiating through an absolute-value kink when faces are parallel. Wall constraints also use vertices. The rotating arm adds an L1 angle-step penalty of 0.003 to prefer smaller motion. Every proposed step is checked against the nonlinear geometry; no LP estimate is a release candidate.

Both arms removed the added starting slack on all 66; neither improved the exact original side on any layout. The largest proposed side reduction from a cleared start was 0.00000125 and neither arm accepted more than one step per case. **Zero candidates and no local score change.** This does not exclude alternative active separating axes or finite topology changes, but spending more iterations in the same legal contact neighborhoods is unsupported. The independent finite-difference Jacobian test agreed within 2.01e-7; the slack-grid control contracted from 2.190000199 to 2.000000020 under pinned v20.

From g9:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.contact_slope submissions/submission_13.csv /tmp/temp8-slopes
```
