# Independent continuation of two cross-group arms

Continue the original J8 word checkpoints from the [R19 cross-group experiment](../groupmix/README.md), matching five additional forward PSD sweeps with no physical word changes, distinct from the original experiment's alternating group schedule. Confirm both endpoints with the unchanged official molecular word kernel and the exact dirty lookup.

| R20 arm | Input E2 | After five more sweeps | Forward J8 T/pass / ANGLE Q |
|---|---:|---:|---:|
| Weights-only | 2.233141958 Ha | 2.228172982 Ha | 1061 / 128 |
| Hybrid exchange/copy | 2.101434903 Ha | **2.085490699 Ha** | 1088 / 128 |

The hybrid gain holds after matched extra fitting (**6.40%** vs stationary). Both assembled ranks stay 300 and each set passed 81,920 dirty checks. This is a new E2 diagnostic, not an official score. The copy-only arm was not part of this continuation, and may rank differently after a longer comparison. The chemistry still misses 0.020 Ha by two orders of magnitude.

Use [the R18 exact-refit script](../../round18/tails/exact_refit.py) with the same dependencies as its recipe and the original `weights/diagnostic.npz` and `mix/diagnostic.npz` from the R19 mixed-lane reproduction, passing `--sweeps 5`.
