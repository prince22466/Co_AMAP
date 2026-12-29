# Inverse dry-cooling candidates (V80)

The goal is the same **nominal next-room temperature**, not the same
ventilation flow or a guarantee of physical equivalence. Given an existing dry
V78 AHU service row, define
`T* = (idle + gain*air0*S0)/(1 + gain*air0)`.
The modeled room cooling power is `C = (idle - T*)/gain = air0*(T* - S0)`.
For a colder supply temperature `S`, solve `air = C/(T* - S)`.
For common mixed air temperature `M`, modeled chiller thermal load is then
`C + air*(M - T*)`. Lower flow saves chiller thermal load when `M > T*`,
but not necessarily otherwise; it reduces fan power if the pressure does
not increase. Native V78 robust rollout score and all acceptance guards
remain authoritative, including its operating-resource no-increase check.
No new score term, reward-policy access, or imposed climate rule is used.

The patch proposes only the next colder native SAT-grid point (below actual
nominal supply) and legal cold limit 285 K, deduplicates candidates against the
existing bank, and abstains when any room cannot obtain its exact target
thermal service at the shared quantized pressure and legal minimum damper.
Positive heating demand, any existing valve use, emergency or unsupported
native state, unavailable extra capacity, and mixed heating/cooling are excluded.
Both nominal scored row and float32 decoded command must agree with the
reference next temperature within 2 microkelvin. This is a numerical
tolerance, not a physical comfort band.

## Reproduce

Run `python patch_equiv.py V78.ipynb V80_equiv_only.ipynb` (or import
`patch_source(source)` to compose with other patches). Set notebook global
`V80_EQUIV_ENABLED=False` for the native candidate bank.
Run `python test_equiv.py` from this directory in the lab checkout.

Diagnostics: `v80_equiv_cold_proposals` counts newly admitted menu rows,
and `v74_selected_equiv_cold_sat_less_air` is the native selection count for
these rows. Five deterministic tests validate the inverse equation, lower
synthetic fan/chiller proxy with hot mixed air, minimum-flow and capacity
abstentions, and V78 disabled-menu parity (synthetic fixture with actual
controller menu). They do not prove improvement on unseen buildings or
physical simulator trajectories. No closed-loop test was run here.
