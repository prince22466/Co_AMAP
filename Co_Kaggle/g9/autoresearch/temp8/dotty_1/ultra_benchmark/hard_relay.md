# Sealed n26 hard collision relay

A blind real-layout recovery test, with no n26 reference poses. Preregistered side scalar 5.62132034356, grid 6.0 and 90% gate 5.659188309204. Twelve matched starts per arm: six independently generated analytic frames and six random grid vacancies. Both arms alternately expand/contract the container, do equal numbers of rotation attempts, then use the same legal scoring and final static polish. The relay passes a translation to a blocking tile; stop/restart chooses a fresh starting tile instead.

Both arms spent 326,400 collision searches. The relay moved much farther and logged 251,403 handoffs, 63,272 accepted spins (versus 18,526), and median 34 changed near-contact edges (versus 22.5). All 408 legal snapshots and 144 polished outcomes passed three v20 routes. Neither arm reached the gate. Best unchanged frame: 5.7071086640. Best actually moved hard state: relay 5.7640832884, stop 5.7435814906. Best polished: relay 5.7071915776, stop 5.7071142414. The saved four CSVs were independently validated; none is an offer. No scaling.

Replay from `Co_Kaggle/g9`:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.ultra_benchmark.hard_relay hard_relay_run
```
The raw generated receipt SHA-256 is `3d6b9f8f4a1b6200be2ecfe56841628a8b76179502939e2ce9383c6582d4b79c`. The stored compact receipt keeps trial-level outcomes and raw run hashes.
