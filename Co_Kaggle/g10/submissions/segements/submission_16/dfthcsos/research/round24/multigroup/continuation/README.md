# R24: curvature continuation

Resume the [eight-step curvature result](../README.md) at SHA-256 009c08ac060b5a9dd5722fd22fb7163ff743ff6841ad68d0a10d9f2428df6c59, retaining its R30/B60/C24 six-bit shape. Perform 16 additional simultaneous exact-curvature word offers and matched cyclic PSD fits. The control makes 16 of the same coefficient sweeps with all words fixed. Every geometry step accepted a tested whole-bank edit.

The unmodified word kernel reports **0.502371801 Ha**, versus **0.600007747 Ha** at the fixed-word control and 0.604391590 Ha on input. That is a further **16.27% decrease** versus matched control. Words changed in 1203 of 1,800 two-body rows relative to the eight-step checkpoint, and all old one-body words are unchanged. The optimistic union-span lower bound is still **0.193384 Ha**, so this geometry still cannot meet 0.020 Ha without new orbitals.

The emitted exact J5 lookup is **7,682 T/pass**, peak ANGLE Q126, scored Q385; all **245,760** exact dirty/padded XOR and undo applications passed. This corresponds to **423.383M** at hypothetical λeff=52, inside only the interim resource scenario. Neither a compliant molecular normalization, complete official verifier pass, nor a new verified speedup is claimed. [Matched fit and exact lookup receipt](receipt.json).

Archive SHA-256: 68a820536dd5f9cdc231bd13cdf27ff32e955fd35b82f2a0e135d41e5f094d13.

~~~bash
python joint_quantized.py "$S14" "$OUT/wide-curvature/joint.npz" "$OUT/wide-curvature-cont" --steps 16 --method exact
python "$R23_LAYOUT/iterated_basis.py" "$OUT/wide-curvature-cont/joint.npz" "$OUT/continuation-exact" --j 5 --low 6 --order 3 --check
~~~
