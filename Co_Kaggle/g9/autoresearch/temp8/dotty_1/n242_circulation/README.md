# n242: multiple full-unit fronts with contact-graph stress routing

The only coordinate inputs are owned S13 n238–240, verified on all four routes, with same-list exact sides 15.924106785321529, 15.948443327300515 and 15.964593587536900. Generate separated front groups from a fixed old-donor-geometry search at side 15.99995. The initial geometric gate requires each sampled frozen aperture to admit a square of side at least .55, mutually separated centers by at least 3.25, and at most .30 maximum actual initial SAT/wall penetration with **all full units present**. These aperture side estimates are sampled lower indications, not global exclusion bounds. n238 has two of its four required sites above .55, so it gets no fitter. n239 admits one triple (.7434/.6685/.6159, true initial peak .23872), and n240 yields two distinct paired starts (true initial peaks .23386/.28072).

For each candidate, isolate each entrant's *measured* native overlap force on existing units. Propagate its displacement through one weighted near-contact graph by sparse linear solves. Wall-aware diagonal pins favor compact directions, and all fronts and surrounding banks can exchange that displacement. Superpose the fields, make one bounded proposal, and then use the entirely unmodified all-free true-square fitter; no prespecified signed separating faces, adjusted tile size, sliced domains, or external poses. The front-sealed comparator removes only the cross-front graph edges for the proposal; the later fitter is exactly the same all-free full-square loss. The direct comparator receives no preconditioner proposal. Each arm uses the same fixed fit-call budgets and wall schedule, though actual solver calls vary. Preflight requires repair side <16.119 and true raw peak <.018 after 380 cap iterations at width 16.09; all nine full-count cases pass this loose gate and receive the single bounded continuation. The optional second push is shared by the two proposal arms, not another restart.

| Source and start | Coupled | Front-sealed | Direct |
|---|---:|---:|---:|
| n239, triple | 16.074767686152 | 16.075796954959 | **16.067874278053** |
| n240, first pair | 16.075620543094 | 16.068372385011 | 16.077352226128 |
| n240, second pair | **16.072296907404** | 16.072422440079 | 16.071078445874 |

Coupled proposals delivered 18.35–19.54% of stress displacement across front divisions (zero for sealed), moved 99–148 donor centers more than .012 at the proposal, and changed 59–63 near-contact edges. The mechanism did trigger distributed changes, but wins only one of three matched starts against direct and none overall. All nine repaired endpoints still have one robust 16-square central chord **on each axis**. The best's chord maxima are 16.0000005707 and 16.0040231126; its two chord obstructions survive independent angle moves of ±.10 rad and respective independent center components <.40637 / .40536. Thus more precision in this basin will not yield sub-16. The exact best 16.067874278053 is worse than the earlier n241-derived 16.032437342672. No score gain, n242 offer or upload; retire this multi-front branch.

Positive control deletes three fixed-seed, separated S13 n239 tiles, then reruns the same unassisted aperture finder on the remaining 236 without reading those pose rows. The detected apertures supply sides 1.0/.973/1.0; all three control policies recover a verified n239 within .00356 side of S13 (15.952000225–15.952001594), none beats S13. Control contraction uses its stated easier width schedule; it was not a growth claim.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=n242_circulation_replay
python -Wignore -m autoresearch.temp8.dotty_1.n242_circulation.fronts submission_13.csv "$D"
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
```

All nine n242 witnesses and three control n239 witnesses passed Decimal, Python repr, and pandas round-trip/default parse-and-save from the actual written bytes. Runtime 16.4s, two workers; no generated binary needs to be archived. Receipt SHA-256 `b0678729ff6392d6022bbc6f1664f55461170355d6da4efa25d82cfa5d0971db`; saved-byte audit `05520c24027fa0a9b05cf938be215ee6fb7b430780793ee5ae87dc252e089c1b`.

Archived raw results: `../constructive_closure/n242-receipts.tar.gz` (includes both n242 report trees; paths relative to Temp 8).
