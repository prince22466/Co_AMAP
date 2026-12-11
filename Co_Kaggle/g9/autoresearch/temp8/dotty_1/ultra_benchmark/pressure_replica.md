# Blind pressure-replica recovery: n18 → n20

**The real blind n18 gate passed once with exchange disabled. No score gain or successful transfer.** Preregistered gate **4.8405880899769995** recovers 90% of the difference from grid 5.0 to sealed S13 scalar side **4.82287565553**. Neither optimizer reads reference poses; n18 poses remained sealed. The sole preregistered transfer target was n20.

Six square-container pressure baths represent poses in normalized coordinates. Side lengths differ by up to 0.29 and inverse temperatures range from 5,000 to 45. Each sweep proposes n local Gaussian moves and two reversible global Fourier shears: shift x as a function of y, or y as a function of x, while coherently turning tiles. The transverse coordinate stays fixed so the negative shear is the inverse. The treatment enables replica swaps across adjacent pressure/temperature states using the cross-evaluated Metropolis ratio. The comparison disables swaps and keeps the same initial seeds, pressure baths, move schedule and budget. Initial coordinates are synthetic deleted grids, farthest-site placements, or a phyllotactic spiral. Each trial retains up to 18 contact-signature-distinct states ranked at the same fixed gate pressure; each gets identical continuous polishing and pinned v20 scoring.

The preregistered budget was eight matched starts per arm, six baths, 600 sweeps, 18 local plus two global proposals per bath-sweep. Both arms certified all 144 archived poses per arm following polish.

| n18 arm | Best exact certificate (max over 3 routes) | Sub-grid outcomes | Recovery gate passes |
|---|---:|---:|---:|
| Pressure + global shears, no swapping | **4.840348466446172** | 40/144 | 1/144, 1/8 starts |
| Same, with exchange | **4.889586868567988** | 36/144 | 0/144 |

The no-swap winner recovers **90.1353%** of the known sub-grid gain but is **0.01747281092 longer** than S13. It came from trial 4, bath 2, sweep 512, rank 16 of 18 by seed overlap: polishing only the top few would have missed it. The exchange arm accepted 108 swaps but produced only one warm-witnessed walk to the cold end. Identical polishing succeeded on a blind sister-arm seed, so seeding/mixing under exchange is a more direct explanation than an inability to finish every qualifying basin. This does not isolate a causal Fourier-shear gain on n18, because both arms used shears. No reference warm-start diagnostic was used.

## Sole n20 transfer

S13 has no n20 poses; grid side is 5.0. Transfer the gate-passing **no-swap** generator once, comparing its two global proposals to the same number of additional local-only proposals, at the same budgets (20 primary tile proposals, still eight matched starts, six baths, 600 sweeps). All **288** polishes passed three v20 parser routes. None beat grid. Best global-shear **5.000000080000002**, matched local-only **5.00000008001522**. Both effectively grid-side solutions. Don’t scale this schedule.

## Reproduce

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch.temp8.dotty_1.ultra_benchmark
python -Wignore -m "$D.pressure_replica" pressure_replica
python -Wignore -m "$D.pressure_transfer" pressure_replica pressure_transfer
```

Preregistration: `pressure_replica/preregister.json`. Receipts: `pressure_replica/blind_receipt.json` (SHA-256 `22f8385b89f8e3fd57f898869c2fd499a49f0c8b6058fce889dc52c4b5ea6c6c`) and `pressure_transfer/receipt.json` (`b57fe2fa51b7d465384d089f5da39715a84ddfb004365b4afe2b41a1277bffa9`). Exact no-swap n18 winner `pressure_replica/noswap_best.csv` SHA-256 `8b085d50883cdc3eef1dadd441adc0a8dfce1793712290434697a3f128f32434`. The two n20 CSVs have SHA-256 `57949877683473a3b7b23300a6a32845b319cffffc2d2d38bc19d9e3f33550b3` (global) and `b89143c407a3f3e324180f88c944ca75d25f5b238d71a57c9fe304f1ac39f7a2` (local only). No Kaggle action.
