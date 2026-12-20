# Submission 15 provenance and verification

`invsqrt.kmb` is a source-built 39-qubit inverse-square-root circuit based on the Apache-2.0 v155 public generator. The source archive used locally had SHA-256 `5d34399e677402091cd18505637c88711dcce9a64ad66e594f1dd1e8651ef405` (Kaggle dataset `dziyanavalenta/q2026-v155-isr-generator`). The candidate uses the generator's all-input checked post-chain and phase-fold passes. Applicable license, notice, and credit files are in `LICENSES/`.

## Local official verifier result

- Status: PASS
- Inputs: every `x` from 1 through 3,133,452, one shot per input
- Score: 63,152.738637
- Qubits: 39
- Mean Toffoli-like count: 1,381.880069
- Rotations: 33
- Circuit SHA-256: `98d3bc238832c8159e1ebac4d2e9684a712c5d8cdaad33565ba7580bfa5002e2`

Against the locally measured reference score of 2,070,562.6, this is about 32.8x. A 35x target requires a score at or below about 59,159, so this verified candidate does not yet meet the target. The recorded run used `--shots-per-x 1`; the competition-default 64 shots per input has not been run on this exact file.
