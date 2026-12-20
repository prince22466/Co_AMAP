# Native-word resident orbital relocation (round 4)

## Scope and controls

Fixed FeMoCo76o113e with the checked organizer FCIDUMP, packaged symmetry
shift, and unchanged submission 14 Givens chart. All tested shapes in this
lane are R16/B20/C20 at 8 bits. No entrant data or altered verifier. These
are two-body E2 diagnostics; no quantum circuit, 30× claim or accepted
submission. E2 must be at most **0.020 Ha** even before the other gates.

The warm seed is the prior round's independent joint geometry plus channel
birth checkpoint, actual native E2 1.233971 Ha. The early seed is the
round 3 linked-diagonal greedy initializer, actual native E2 2.820695 Ha.
Each in-seed control repeats the same order of 16 groups and the same
exact positive spectral refit. Do not compare the two different starting
points as if a single treatment produced the difference.

## New changes to the dictionary

For each group, hold all other groups fixed. Let F be current projector
rows, Q an orthonormal basis for their row span, M the remaining target
after holding the other groups fixed, and P=Q^TQ. The exact local squared
error gain for a rank-C PSD projector Gram is the squared norm of the
largest C positive eigenvalues of Q M Q^T.

The **single-row** method probes both top directions of (I−P) M (I−P)
and off-span innovations from (I−P) M Q^T. Each symmetric direction
generates rank-one orbital eigenvectors and small geodesic perturbations
of the closest old orbital. Round all proposed vectors to actual 8-bit
words first and recover actual orbitals; enumerate all one-row swaps in
the group, at most two nonnegative updates per group. Cache the union's
projector Gram and target second-moment matrices to cheaply estimate
gain; accept winning replacements only after a direct PSD refit and exact
residual test. The random control has analogous nearby and free probes.

The **paired-row** method instead ranks nearly orthogonal resident pairs
by overlap of their cross projector with the same omitted modes. Move both
together, preserving the sum of their rank-one projectors before encoding
if they are exactly orthogonal; this preservation is approximate for
other pairs. Try six signed angles from 0.025 to 0.12 radians, round both
to real words first, evaluate exact refits, and accept a strictly improving
pair. The paired random control selects the same number of eligible pairs
uniformly and runs exactly the same angle and checking logic. The original
one-angle lattice polish is an independent stronger local control.

## Measured E2 in Hartree

| Warm native b8 seed (1.233971 Ha) | E2 | Distinct rows changed |
| --- | ---: | ---: |
| 6 fixed dictionary coefficient sweeps | 1.225655670 | 0 |
| 6 random single-row relocation sweeps | 1.225655670 | 0 |
| 6 residual-ranked single-row relocation sweeps | 1.225493554 | 1 |
| 6 random paired-row sweeps | 1.224424819 | 77 |
| 6 residual-ranked paired-row sweeps | 1.224300684 | 66 |
| 6 previous lattice polisher sweeps | 1.223670321 | See receipt |
| 12 previous lattice polisher sweeps, split 6+6 | 1.223590600 | See receipt |
| 6 residual-ranked paired-row + 6 previous lattice sweeps | **1.222385701** | See receipt |

| Early linked-diagonal greedy seed (2.820695 Ha) | 4-sweep E2 |
| --- | ---: |
| Fixed dictionary | 2.673781435 |
| Random single-row relocation | 2.672886760 |
| Previous lattice polisher | 2.529906255 |
| Residual-ranked single-row relocation, cross and external proposals | 2.516748846 |
| Residual-ranked single-row relocation, cross proposals only | **2.495521331** |

The early physical relocation takes 112 accepted atomic edits (80 unique
orbital rows, 68,240 screened proposals), vs 27 edits (24 unique rows) for
random. Its E2 is 5.84% lower than random but only 0.52% lower than the
previous lattice method. Reallocating the same proposal cap to cross-only
modes gives 117 accepted operations and 89 distinct rows, for 1.36% lower
E2 than the previous lattice method. This omits the external eigensolver;
the reported wall time difference is not controlled for machine load.

The full early cross-and-external relocation lead survived a matched
continuation from the four-sweep checkpoints: after 350 identical L-BFGS
iterations, continuous E2 was 1.228923332 vs 1.251368595 Ha for the legacy
lattice treatment. After restoring b8 words and four identical lattice
polish sweeps, the official E2 comparison was **1.250486316 vs 1.272644106
Ha** (1.74% lower E2). Both are still worse than the warm-seed best
1.222386 Ha. Cross-only was not given the longer continuation in this round.

The warm single-row physical search screened
54,840 trials and found two accepted edits to one distinct row. The warm
residual-ranked pair treatment used 47 accepted pair updates (94 row
update operations before deduplication), about 0.010% lower E2 than uniform eligible
pairs and slightly worse than six legacy lattice sweeps. On the equal
12-sweep comparison its paired+lattice continuation is 0.0985% lower E2
than lattice+lattice and remains **61.12 times** the chemistry gate. Same
counts do not imply equal wall time. These are deterministic research
comparisons on one seed per stage, not a significance or global
infeasibility claim.

## Reproduction

Prepare the organizer FCIDUMP+Kickmix dependencies, this module, and the
round 3 fit functions (quantized_pursuit.py, compact_integer.py,
check_compact_words.py). This uses the same fixed input source archive and
shape as round 3. Exact checkpoint hashes and step trails are in each
receipt. Early seed SHA-256 is
5a9767ef274cd9d3377bcc8b8942536f2d3e050dfaf0d1f21ebdbfe20ede1250. Warm:
6cd0fcea5d5967766ee9933fb6e5d14b18b127fe2839859e760b79127f3b867d.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$ROUND3_FIT:$OFFICIAL_SCORER:$KICKMIX_SITE:$PYTHONPATH"
python relocate_words.py --test

for m in fixed random cross; do
  python relocate_words.py --source "$S14" --seed-npz "$WARM" \
    --out "warm-$m" --method "$m" --steps 6 --proposals 28 --swaps 2
  python relocate_words.py --source "$S14" --seed-npz "$EARLY" \
    --out "early-$m" --method "$m" --steps 4 --proposals 28 --swaps 2
done
for m in pair-cross pair-random; do
  python relocate_words.py --source "$S14" --seed-npz "$WARM" \
    --out "warm-$m" --method "$m" --steps 6 --proposals 36 --swaps 2
done
python relocate_words.py --source "$S14" --seed-npz "$EARLY" \
  --out early-cross-only --method cross-only --steps 4 --proposals 28 --swaps 2
python "$ROUND3_FIT/compact_integer.py" --source "$S14" --seed "$EARLY" \
  --out early-lattice --bits 8 --sweeps 4
python "$ROUND3_FIT/compact_integer.py" --source "$S14" --seed "$WARM" \
  --out warm-lattice --bits 8 --sweeps 6
for m in pair-cross lattice; do
  python "$ROUND3_FIT/compact_integer.py" --source "$S14" \
    --seed "warm-$m/diagnostic_seed.npz" --out "warm-$m-then-lattice" --bits 8 --sweeps 6
done
python "$ROUND3_FIT/check_compact_words.py" --out official-parity.json \
  warm-pair-cross-then-lattice/diagnostic_seed.npz \
  warm-lattice-then-lattice/diagnostic_seed.npz \
  early-cross/diagnostic_seed.npz early-lattice/diagnostic_seed.npz
for m in cross lattice; do
  p="early-$m"
  python -c 'import numpy as np,sys;p=np.load(sys.argv[1]);np.savez_compressed(sys.argv[2],U=p["u"],W=p["w"])' \
    "$p/diagnostic_seed.npz" "$p-continuous-input.npz"
  python "$ROUND2_RECIPE/packed_fit.py" --init "$p-continuous-input.npz" \
    --shape 16 20 20 --rank 440 --steps 350 --out "$p-continuous.json"
  python "$ROUND3_FIT/compact_integer.py" --source "$S14" \
    --seed "$p-continuous.npz" --out "$p-continuous-words" --bits 8 --sweeps 4
done
python "$ROUND3_FIT/check_compact_words.py" --out official-continuation-parity.json \
  early-cross-continuous-words/diagnostic_seed.npz early-lattice-continuous-words/diagnostic_seed.npz \
  early-cross-only/diagnostic_seed.npz
```

The official parity helper fills identity offsets with zeros and encodes
the corresponding one-body rows solely to satisfy the evaluator's input
requirements. It reports unchanged official E2 from the scoped two-body
word table; it is not a useful check of a real H1/offset design. No ANGLE,
resource or official score validation was attempted. Synthetic tests
covered cache/explicit fit agreement, exact chart decoding, monotonic full
residual and trace preservation on orthogonal paired rotations.

