# Round 05: changing the batch width or the initial orbital dictionary

**Best exact result remains [13.063731919×](../round04/README.md).** Neither independent route below produced a new best or reached 15×.

## Re-batching the exact lookup

[The re-batching screen](REBATCHING.md) enumerates legal batch widths and low/high address splits for the existing full-cache quotient compiler. It holds the factorization, angle order, and 7-bit words fixed. Its best width is still J=5. For J=4 the modeled 5,168 lookup Toffolis per pass matched the official run exactly: **10.73602×**, 78,016 official shots passed, 398 scored qubits and 121 maximum lookup wires. The independent arbitrary-word checks passed. This rules out a gain from changing batch width *within this compiler family*, not from a different synthesis architecture.

## Building the orbital dictionary from the target integrals

[The target-only initialization experiment](TARGET_GREEDY.md) uses newly generated rank-one orbitals, not a split of the inherited dictionary. The target's unconstrained spectral truncations for (18,63,23) and (24,47,18) were 3.506 and 2.828 mHa. But at the actual newly constructed orbitals, the respective unrestricted-covariance error floors were **221.696 and 232.699 mHa** against the **20 mHa** threshold. These lower bounds relax coefficient and group restrictions; they therefore reject weight-only refinement of these particular dictionaries. The initial grouped fit errors are achieved values and are not lower bounds. No candidate was submitted to the circuit verifier from either initializer.

## Suggested next screen

Skip another sweep of batch size in this compiler and skip weight-only refinement of the tested dictionaries. A different lookup architecture needs to address the current 874 lookup Toffolis/pass gap, or new learned orbital directions need enough overlap with the target before quantization and compilation. Do not equate any diagnostic bound with a verified score.
