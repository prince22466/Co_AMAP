# n86 signed handoff: one relative-motion release is not enough

This is a geometry-only conditional no-fit preflight, not a packing result.
The material gate is side `9.815535407` (owned n86 is about 9.820535407).
Each of the 65 original upright roles stays exactly upright, and each
originally tilted tile can independently rotate by up to 1.25° from its
near-exact, archived nominal bearing. Nothing is fixed in absolute position.

The graph lists 215 owned labelled near-contact pairs (nominal SAT gap
<0.000003, independently checked). Write `d_ij` for current relative
centers and `d0_ij` for the owned ones. An interface is **released** if
`‖d_ij−d0_ij‖₂ > .030`. All ordinary SAT branches remain available.
This is not contact persistence: no touch, wall clamp, or equality is added.

## Results

* **At least two of the 215 contact-relative displacements must exceed
  .030** for a material improvement within the stated angle inventory.
  A singleton outside the archived 26-edge support cannot affect its
  original proof. Of the 26 inside, 25 close after allowing the actual
  backup-path-generated relative radius on that edge. The weakest closed
  bound is 9.81554466909999 (margin 0.00000926210).
* The only edge whose SAT branches require a split, (72,75), has at
  most .060 relative motion via 72→74→75. Its old face gives lower bound
  9.81626621259. Its one possible alternative, the negative perpendicular
  of tile 72, gives lower bound 9.83968382923. Under the ≤.060 budget that
  alternate requires a pivot of 72 >1.1033°, relative displacement at
  least .05848401396015, and projection at least .02848401396015 along
  its separating normal on **each** of the two .030-limited legs. The
  remaining six signed faces are impossible even before global stress.
* **If (72,75) is one of exactly two releases**, a focused partner screen
  closes 213 of 214 possibilities. It transfers 379 existing branch
  certificates and re-solves 49 branch stresses (48 close; one not).
  The only partner still unresolved is (72,74). This does **not** screen
  two-release pairs that omit (72,75).
* Even in that pair, if (72,75) switches axes, the verified lower is
  9.83921426137. If it keeps the old face but (72,74) switches to tile
  72's negative perpendicular, the lower is 9.88272886186. This second
  alternate also needs at least .1159256508923 relative center motion
  (budget .120). Both old faces together are unresolved: lower bound
  9.81544484384. They nevertheless need **more than .109 absolute
  tangential relative displacement on (72,74)**; below that cutoff the
  interval-verified lower is 9.81554523336. On the allowed backup path
  72→71→73→75→74 (four .030-limited legs), reaching that tangential change
  makes every leg project **more than .019** in the same oriented old
  tangent direction, by triangle/projection arithmetic. This is a geometric
  necessity, not evidence that the slot can close.

## Method and verification

Removing a row alone is not a physical proof. Each deleted graph link still
has a relative-motion upper bound by summing protected neighbor changes
on a shortest surviving path, often .060–.090. Where an alternate face
really can separate, branch on exact physical signed face choice and preserve
the corresponding unit support inequality. To verify a branch cover,
bound the maximum signed projection via its nominal projection, rotation
of the tangent projection, and bounded relative displacement. The physical
support is at least 1 and at least the signed smooth Taylor lower envelope.
For same nominal bearing with two independently rotated owners, use the
archived midpoint lemma; either owner pays for the shared normal. The two
quoted motion thresholds minimize support-minus-old-projection exactly by
derivative signs on the permitted bearing interval(s).

Each stress weights necessary SAT and wall inequalities from the previous
`ultra_86_stress/` method. Some branch proofs also use projections
`|u·(d_ij−d0_ij)|≤r` with 16 fixed directions, which every Euclidean
motion ball satisfies. The linear program chooses nonnegative multipliers
only; it does not fit physical centers. The strongest switch certificates
use only a few of these translation rows. A transfer checks that the
second release is unused in the stress and that a protected backup path
proves an equally tight bound on the central released edge.

`audit.py` independently reconstructs all nonzero rows from the pinned
owned CSV and checks the graph/path cover, signed separator guards and
weighted bound using directed 47-digit interval arithmetic without
running any solver. It rechecks the inherited four-parser physical n86
control (no new candidate). Larger angle changes, altered upright roles,
globally newer packings, or two-release pairs outside the modest shortlist
are not excluded. An unresolved lower bound is not a feasible placement.

Run from `Co_Kaggle/g9`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_86_release.release autoresearch/temp8/dotty_1/ultra_86_release
python -m autoresearch.temp8.dotty_1.ultra_86_release.audit autoresearch/temp8/dotty_1/ultra_86_release
```

Depends on the archived `dotty_1/ultra_86_stress/` source and frozen
receipt/control, owned S13, pinned official v20, and NumPy/SciPy/pandas/mpmath.

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xzf autoresearch/temp8/dotty_1/check_0643/n86-topology-evidence.tar.gz -C autoresearch/temp8`. Archive SHA-256 `2e2db9358f6c3e582a2efd2aff1de79f44f519b86976af0fc82a0498d3150511`.
