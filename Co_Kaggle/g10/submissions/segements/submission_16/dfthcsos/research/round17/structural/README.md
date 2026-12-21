# An entry-count obstruction for strictly sparse FeMoCo atlases

A packed pair matrix from R groups, each confined to B canonical coordinate directions, can occupy at most R B² **ordered** matrix entries. Relax the problem all the way to arbitrary values on any entries, discarding group structure, positive semidefiniteness, symmetry, coefficient rank limits and lookup cost. The best possible approximation with p entries keeps the p largest magnitudes. Its residual is exactly the squared tail of the fixed packed target.

The measured optimistic relaxation needs **1,444,981 of 8,561,476 ordered entries** to reach 0.020 Ha. Therefore any canonical-coordinate atlas with at most 646 total directions counted with multiplicity across groups misses the gate, even if all 646 were in one group and could attain the optimal matrix support: 646² is only 417,316. At least **1,203** such directions are needed even with one group.

| Tested aspect ratio | Canonical R B² relaxation floor (Ha) | Arbitrary two-sparse physical row floor (Ha) | Arbitrary four-sparse physical row floor (Ha) |
|---|---:|---:|---:|
| R38/B17 | 1.083092 | 0.313759 | 0.029248 |
| R32/B19 | 1.056992 | 0.302698 | 0.027325 |
| R27/B23 | 0.954901 | 0.259197 | 0.020337 |
| R22/B27 | 0.903352 | 0.237418 | 0.017168 |
| R18/B33 | 0.820076 | 0.202790 | 0.012581 |
| R14/B43 | 0.712911 | 0.160690 | 0.007759 |

The generalization uses at most k(k+1)/2 packed coordinates per exactly k-sparse real physical orbital row. B rows can therefore cover at most B k(k+1)/2 coordinates in a group, before overlap, even allowing an arbitrary signed matrix on their Cartesian product. This excludes every *exactly* two- (or three-) sparse family at the tested shapes, not just the specific atlas search. R27/B23 even fails the four-sparse relaxation. The four-sparse bound for wider groups falls below the chemistry threshold but does not show existence. The canonical bound applies to the ideal exact canonical construction, not to an arbitrary dense row after rotation or to models with nonzero physical tails. A sparse model remains useful as an initializer, but a qualifying final model in this envelope needs richer physical support, a different factorization structure, or both.

[Full receipt](canonical-oracle.json) includes the adjacent tails at the threshold. In the unchanged [Round 15 setup](../../round15/init/README.md), run `python canonical_oracle.py "$S14" canonical-oracle.json` and `python test_canonical_oracle.py`.
