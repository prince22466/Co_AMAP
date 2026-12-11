# Temp 8: what keeps the n=138 chevrons jammed?

For every consecutive pair in a full row or column, bound both would-be transverse separating axes from above. If neither can reach projection 1 (the minimum total support for two unit squares), separation must use a near-longitudinal axis. With transverse separation at most D, this entails longitudinal spacing at least the minimum of (1 − D sin θ)/cos θ over permitted angles. Add the conservative spacings plus the two end half-widths. The resulting lower bound is conditional on the specified center/angle neighborhood, not on all 138-tile geometries.

All ten immediate-release finishes contained a certified chain: allowing every coordinate and every angle to move by up to 0.01 (coordinate units and radians respectively), the minimum lower bound across the ten neighborhoods was 11.99600033, excluding the 11.990 target. At 0.03 units / 0.02 radians the bound stopped excluding these neighborhoods; this is not evidence that a packing exists there. A known exact grid passed pinned v20 and the numerical scalar minimum was cross-checked independently.

Then perturb 7–9 sites selected to hit **every** full chain versus the same number of randomly chosen sites: 24 refits from six of the original basins. Despite the large mixed position/angle kicks, each refit had a surviving chain excluding its new local neighborhood. Best LP estimates 12.00067513 guided versus 12.00053904 uniform. **No candidate or local score change.** The next generator should create a different discrete structure instead of temporarily disturbing the same chains.

From g9:

    PYTHONPATH=. python -m autoresearch.temp8.dotty_1.chain_certificate submissions/submission_13.csv /tmp/chain_certificate.json
    PYTHONPATH=. python -m autoresearch.temp8.dotty_1.chain_break submissions/submission_13.csv /tmp/chain_break
