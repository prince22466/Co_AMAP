# Frozen held-out port calibration

Scope: first previously saved cold sub-grid n=11 layout from the general difference-map arm in archived trial order. No S13 layouts, no other solver arms, no substitute target or layout. Sub-grid means worst of the three accepted v20 routes <4. Use the first retained CSV matching its recorded SHA, not a reconstruction or a subsequent run.

Before reading any selected arrangement, the encoder gates were committed to parent with board 760c642b:
* Ordered face of i, one corner of j: signed perpendicular gap within ±0.0001; other three j corners all at signed distance ≥0.01 on the exterior side; edge-relative tangential coordinate strictly within (0.01,0.99).
* At each square the incoming corner is an endpoint of the outgoing face; orient its unit tangent from this corner toward its opposite endpoint. All three consecutive signed 2-D cross products have same nonzero sign and magnitudes ≥0.05. This admits either chirality.
* The triple includes the unique exterior extreme owner on at least one width-defining axis (extent within 1e-8 of true max axis extent); ownership margin to the next square ≥1e-4. Use the first lexicographic qualifying directed oriented triangle. No cycle means zero fit calls.
* If eligible: hide all three centers and both withheld contact ports. Identical directed arcs, orientations, and eight other tiles in both arms. Reveal one 1/64 tab to the conditioned arm; compute eight midpoint scales per arm, same physical translation/compaction cap, single CPU ≤120 seconds per arm. Both arms must have full 11 three-parser-legal; conditioned side at least .002 better, and no wider than reference +.002. Diagnostic recovery, not an actual scoreboard gain. No changing gate after seeing poses.
