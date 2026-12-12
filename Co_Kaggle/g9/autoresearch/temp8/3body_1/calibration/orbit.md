# Symmetric deformation of the independently generated n=28 control

**No score improvement.** Use the classical 28-square construction
from `gates.md` and optimize orbit representatives jointly. Half-turn
symmetry uses 14 representatives and four-fold uses seven. Apply
coordinate/angle perturbations to representatives, then minimize
contact and wall violations in the smaller space. Compare an
orbit-only refit with releasing symmetry for a full-layout refit.
No S13 positions are used.

| Generator | Starts | Best exact side, orbit | Best exact side, released |
| --- | ---: | ---: | ---: |
| Half-turn | 18 | 5.8284511502 | 5.8284279203 |
| Four-fold | 18 | 5.8284297877 | 5.8284279698 |

All 36 starts failed the stronger target of 5.8248429128. The
released candidates are still on the same side as the classical
5.8284271252 control, just with slightly larger clearance. This
does not rule out a different symmetry-breaking arrangement.
The [case record](https://squaremath.org/cases/28.html) credits
Ellsworth's shorter annealed arrangement, 5.8244446167, which is
already effectively the S13 side; this test did not use its positions.

Next try an initial geometry whose centers are not on the classic
orbit scaffold, or use an annealing move that changes the arrangement
instead of another perturbation in the same class. The half-turn and
four-fold unfold checks each yield 28 distinct tiles and recertify
the classical baseline to the same side.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/calibration/test_orbit.py"
python "$dir/calibration/orbit.py" /tmp/orbit-28
```
