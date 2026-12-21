# Round 17: compact coverage, exact lookups, and a sparsity obstruction

* [The ordered-entry obstruction](structural/README.md) rules out all purely canonical sparse coordinate atlases at the tested sizes, even with unlimited signed coefficients and perfect choice of supported entries. It also rules out all exactly two- or three-sparse physical row families at those sizes. Use sparse initializers to find organizing structure, then enrich the physical orbitals rather than continuing to reweight them in place.
* [Wider coverage-guided atlases](aspect/README.md) test whether the compact R22 geometry can restore an actual numerical Gram rank above 290 while retaining the geometry and resource gains. This is a necessary threshold, not a sufficient chemistry test.
* [Native lookup composition](native/README.md) widens the exact resource headroom of four existing atlases without changing any chemistry.
* [Independent signed/asymmetric palette](spectral/README.md) tests direct residual-guided row atoms as an alternative initialization.
* [Full-size comparison](full/SEVENTEENTH_PLANE.md) is a separate official-verifier lane.

The 30× official gate is unchanged; none of these compact experiments passed 0.020 Ha E2.
