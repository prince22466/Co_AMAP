# Exact one-body transfers before the final refined geometry

Both candidates use the original 7-bit FeMoCo R33/B59/C28 shape and
unchanged fixed organizer shifts and verifier. Neither changes the
two-body array after the indicated geometry is fixed.

| Exact lookup and word result | One-body E1 | Two-body E2 | Pre-rejection product |
|---|---:|---:|---:|
| Legacy profile continued from R25 | 0.017218124 Ha | 0.222636925 Ha | 588.419080M |
| New scaled profile and split-wave rounding | 0.017105761 Ha | 0.204249042 Ha | 582.941837M |

Both pass E1, exceed the two-body error limit of 0.020 Ha, and pass all
245,760 dirty/padding/XOR/undo checks. Each product comes from
measured effective normalization and the actual unmodified resource
calculation on emitted angle circuits. Neither is an official score.

Follow `qualify.sh` (legacy geometry) or `transfer_e1.sh` (already
normalized physical geometry) with the helper directories from R24 and
R25. Both arguments and exact archive hashes are recorded in the
receipts. [Legacy audit](plain-exact.json) · [Wave audit](wave-exact.json).
