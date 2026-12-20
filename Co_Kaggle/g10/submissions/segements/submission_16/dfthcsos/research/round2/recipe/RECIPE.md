# Original fixed-FeMoCo shape fitting
**Research only.** No external competitor code, assets, or other competition
tracks were used. This lane does not have a qualified Submission 16. The
verification benchmark remains 20 mHa maximum error for each component,
strict gap and normalization thresholds, and the original angle circuit
contract. No continuous-factorization residual is a submission score.

## What the actual primary sources support
- [Low et al., PRX 15, 041016, Sec. IV and Table IV](https://arxiv.org/abs/2502.15882)
  illustrate FeMoCo-76 with (R,B,C) = (15,57,19), random-unit-vector
  initialization, Adam, 10^5–10^6 GPU steps, lambda regularizer scale 100 Ha,
  two-body scale 10 mHa and gap targets 4–8 Ha. They can optimize symmetry
  shifts and select by CCSD(T) correlation-energy error. The competition
  freezes its shift and checks full integral Frobenius errors instead.
  By the fixed-shift packed ERI rank bound, RC=285 alone cannot hit 20 mHa.
  Therefore the paper's small tuple is not a ready competition recipe.
- [Official organizer starter kit v4](https://www.kaggle.com/datasets/sohier/verifiable-circuit-compilation-starter-kit/versions/4)
  has a pinned fixed-shift trainer and the (65,60,60) FeMoCo-76 baseline,
  named as a 50,000-epoch run. `train_df_thc_qaggle.py` accepts R/B/C,
  enforces the frozen shift, adds gap and normalization penalties, and
  uses the FeMoCo defaults `rho=0.0001` and `epsilon_dfthc=0.010 Ha`.
  It allows random or NPZ initialization, but resizing a seed only slices
  and pads parameter prefixes: it does not redistribute chemistry over
  materially fewer factors. The trainer declares Python ≥3.13 and
  NumPy/H5py/JAX/Optax dependencies. These sources were read, not executed.
  The pinned trainer file SHA-256 starts `e51b7559918ac173`.

## Independent one-thread optimization
Work only with the checked FCIDUMP and fixed shift. Pack unique orbital
pairs in orthonormal coordinates (multiply off diagonals by sqrt(2)).
For each group, P_r contains rows vec(u_b u_b^T), and X_r = W_r^T P_r.
The full residual is norm(X^T X - H_shifted)_F. Optimize

    L = 1/4 * (||X X^T||_F^2 - 2 tr(X H_shifted X^T) + ||H_shifted||_F^2).
    ∇_X L = (X X^T) X - X H_shifted.

Use L-BFGS and the exact normalization derivative for each orbital vector.
The gradients pass ten synthetic directional finite-difference checks and
the explicit-versus-spectral evaluation check. To accelerate fitting,
use the largest 352–440 target eigenpairs for the intermediate gradient;
each progress point computes the **full** fixed-shift residual, not the
rank-truncated metric. The first initializer constructs group dictionaries
from orbital eigenvectors of the target spectral fragments and greedily
selects projectors that most reduce least-squares error within the group.
It is an original deterministic approximation, not the published trainer.

| Shape and initializer | Initial exact E2 | Last exact E2 | Interpretation |
| --- | ---: | ---: | --- |
| R12 B48 C28, original FCIDUMP spectral projectors | 6272.820 mHa | 1014.943 mHa after 80 iter; 243.451 mHa after 1,000 continuation iter | Large numeric progress, still 12.17× above the E2 allowance. |
| R32 B76 C10, swarm's original eigen-seeded Procrustes initializer | 301.131 mHa | 127.191 mHa after 450 iter | Diagnostic higher-width comparator; 6.36× over allowance even before angles. |
| R16 B24 C19, original compact resource-friendly projector seed | 9848.895 mHa | 1341.401 mHa after 220 iter | Fits the analytical beta=8 resource envelope only if an actual circuit meets the lookup budget; fails this continuous E2 screen. |

Run, using the official verifier on PYTHONPATH with the real FCIDUMP:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python packed_fit.py --self-test
python packed_fit.py --shape 12 48 28 --steps 80 --rank 352 --seed 16 --out R12-B48-C28.json
python packed_fit.py --shape 12 48 28 --steps 1000 --rank 440 --seed 16 \
    --init R12-B48-C28.npz --out R12-B48-C28-long.json
python packed_fit.py --shape 16 24 19 --steps 220 --rank 440 --seed 16 --out R16-B24-C19.json
```

The higher-width continuation used seed SHA-256
`93d1849918271754ba70283864d2caf2b0c3b00868c3bd95641ec03e480ce165`
from the swarm's original eigen-based grouped initializer (120 steps) and
eight Procrustes/refit rounds (72 iterations per round). Given that output
as `GROUP_SEED`:

```bash
python packed_fit.py --shape 32 76 10 --steps 450 --rank 440 --seed 16 \
    --init "$GROUP_SEED" --out R32-B76-C10-from-procrustes.json
```

These NPZ files hold only U and W (two-body coefficients); an independently
fit identity coefficient, matched one-body eigenvectors, Givens encoding,
and default-shot end-to-end verification are still needed.

## Shape and resource choice
The official QROAM model has discrete thresholds. At R12/B48/C28 and J5,
lambda_eff=46.86 Ha, beta=7 leaves ~949 loader Toffolis per pass, while
beta>=8 already misses 30× even with free lookups (heuristic qubits jump
351→622). In contrast, R16/B24/C19 at beta=8 on the same assumptions has
heuristic Q=332/T=3724 and a budget of ~1,346 angle Toffolis per pass;
R64/B12/C5 has Q=315/T=3572 and a budget of ~1,576. These compact
low-B tuples meet the simple RC/rank counting threshold and avoid that
specific QROAM jump, but no fit passing E2 is established. Neither budget
asserts high-enough precision or a circuit construction.

Candidate selection should first measure continuous E2 with quantization
headroom (<10–15 mHa), then match the official one-body and gap checks, and
only then spend effort on Givens-aware angle pruning and compilation.
Do not globally infer infeasibility from short nonconvex optimizer runs.

`fit_receipt.json` holds compact results, input/source fingerprints, and selected checkpoints.
