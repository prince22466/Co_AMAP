# n55→56: transport a defect through mobile angle-coherent domains

**No score offer.** Best 56-square width **8.000000139673515** after targeted detour and polishing, still above the exact 8.0 S13 grid fallback. All stated actual unit-square widths pass pinned local v20 with preserved coordinate text, Python float strings and default pandas parse-and-save. No Kaggle submission.

## S13 donor and route search

Input is the same S13 CSV (SHA256 `ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616`); n55 side 7.9457710075. The donor has a fourteen-tile approximately −22° stripe, two large opposing axis corner banks, and a four-tile gateway. Build a Delaunay triangulation of centers, then a linked graph of interstitial triangle circumcenters. Approximate the donor's frozen clearance at each anchor by optimizing the prospective entrant size via exact SAT at fixed center/angle. The computed receiving pose capacity is a lower-bound witness only, not a certificate of global maximal clearance.

At each continuation stage alternate coherent translate/rotate motion of the stripe, separate corner regions, and the entrant, followed by a full release of every tile pose. The entrant is initially small during transport but is restored to side 1 at the end. Nothing in the exterior is frozen. The matched alternative grows at the chosen destination with the same sizing, domains, and optimizer iterations. Search box 7.99975.

- Ten initial matched routes: best transport 8.000005172218403 vs destination-only 8.000013978624207. Transport has worse median 8.06668 vs 8.03326. Capacities along several straight graph routes go through zero before reaching their destination. Route 5 incurs peak violation 0.1181 and ends more than two units from its intended waypoint. Route 9's center samples appear partly clear (minimum 0.36676); collective motion supports a last-stage entrant cap 0.99994 at its own position, but a seven-link axis contact span survives in the **whole** packing.
- Nine separate refined routes: adjust each anchor's center and bearing continuously in its own local box and sample interiors of the connecting segments instead of relying on endpoints. Best independently found frozen pose fits a 0.7173029 square, weaker than a separate external-to-this-script continuous location overlay check. All selected graph routes are blocked at some sampled interior point: frozen throat estimates range from −0.25409 to −0.01344. Holding a smaller seed while crossing, then growing only after reaching the final waypoint, still yields best guided 8.000096539197928 vs destination-only 8.00001342270043. This diagnoses the tested routes, not every mobile path.
- Fixture: shrink four corner positions inward so they admit only side 0.8302972 at the intended entrant pose. The same coherent-and-free movement restores the analytic five-square arrangement, width 2.7071087767882706. The control explicitly seeds the central diagonal, not blind discovery. Variable-size SAT kernel finite-difference gradient maximum error 1.93e−9 over 24 checks.

## Full-unit detour test and conditional span

The winning transport layout has a vertical chain of eight almost perfectly aligned tiles. The conditional separating-axis lower bound is 7.9998142, assuming simultaneous center coordinate and angular deviations at most 0.004 from that layout. This excludes the specific neighborhood at side 7.99975, not full n56, nor arbitrary changes along the rail.

Attempt to push a full-size tile out of the rail by a phased worldline. Every tile remains present, and adjacent groups and all individual poses move. Test both directions, amplitudes 0.32 and 0.57, and each of the six interior rail tiles, and compare to movably pushing the nearest nonrail tile instead. All 48 instances completed (24 per arm). The best exact widths 8.000000139673515 (rail) and 8.000000139904476 (control) are effectively tied at side 8 plus solver clearance. Conditional bounds no longer forbid 7.99975 in 19/24 targeted cases and 17/24 controls, but both arms still return an eight-span near-axis chain and no actual full-unit packing below 8. Do not equate loss of a local lower-bound certificate with feasibility.

## Reproduce

From `Co_Kaggle/g9`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch/temp8/dotty_1/ultra_56
M=autoresearch.temp8.dotty_1.ultra_56
g++ -O3 -march=native -shared -fPIC "$D/sized.cc" -o "$D/sized.so"
python -m "$M.transport" --baseline submissions/submission_13.csv --out replay_56_probe --trials 10
python -m "$M.wide" --baseline submissions/submission_13.csv --out replay_56_wide
python -m "$M.carry" --input replay_56_probe/best56_transport.csv --out replay_56_carry
```

Receipts: `probe/receipt.json`, `wide/receipt.json`, `carry/receipt.json`. Final exact bytes `carry/best56_critical.csv` SHA256 `8713c42e9c332e4a8be8ae915365d8c72e589b44b18466511f4fc31841fa6ad4`. Generated `sized.so` is not meant to be distributed. None of the CSVs is a Kaggle submission.

