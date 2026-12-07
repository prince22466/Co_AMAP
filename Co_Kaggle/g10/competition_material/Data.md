# Dataset and functional contracts

Sources: [official competition data](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data), [companion paper v1](https://arxiv.org/html/2610.23832v1) (Sections II.3, III.1–III.3 and Appendix A), and the accompanying PDF.

The three tasks optimize fault-tolerant quantum circuits. The official executable verifiers and metric take precedence over this summary. Test randomness depends on the circuit hash and competition salt. Preserve required registers, clean workspace and correct phase; measurement-based uncomputation is permitted.

## invsqrt — Benchmark I

Implement

$$
|x\rangle|0\rangle \mapsto e^{2\pi i/\sqrt{x}}|x\rangle|0\rangle.
$$

- Exactly one named quantum register, x, containing 22 distinct qubits.
- Integer domain: 1 through 3,133,452 inclusive.
- 64 shots per input; 200,540,928 total.
- Restore x and return all scratch to zero.
- Zero failed shots permitted.
- Phase tolerance in turns, with circular distance modulo one:

$$
\tau(x)=2^{-24}/\sqrt{x}.
$$

The phase error margin also affects rotation synthesis cost; see Evaluation.md.

## dqi — Benchmark II

Reed–Solomon code [4095, 4025, 71] over GF(2^12), with error weight at most 35. The circuit receives syndrome s and classical measurement record c, not the underlying error vector e.

- S0 through S69: 70 syndrome registers, each 12 qubits (840 input qubits).
- E0 through E4094: 4095 classical record registers of 12 bits each (49,140 bits).
- Restore syndrome and clean workspace; required phase is

$$
(-1)^{c\cdot\operatorname{bin}(e)}.
$$

- 102,400 randomized shots.
- Error weights follow the distribution in paper Eq. (44), not a uniform distribution over weights. Conditional on weight, positions are sampled without replacement and nonzero field symbols uniformly.
- Use the official verifier for field representation, register bit order and syndrome convention.
- Failures increase the repetition overhead; see Evaluation.md.

## dfthcsos — Benchmark III

Submit Boolean ANGLE oracles together with the factorization and ordered Givens tree. For N orbitals and batch size J, the paper specifies 1 <= J <= N-1 and K = ceil((N-1)/J) batches. Angle batches overwrite the previous batch in place; reverse traversal clears the target. Named registers are selection and target; selection width is ceil(log2(N+RB)), and target width is beta*J, with beta the angle precision. See paper III.3.4–III.3.6 for fixed-point conventions and final-batch handling; use the verifier for exact serialization and register requirements.

- Each ANGLE circuit must use at most 128 qubits.
- Reconstructed Hamiltonian accuracy is constrained to 20 mHa (0.020 Ha); check both one- and two-electron residuals using official conventions, including symmetry corrections.
- The reported competition lower bounds are Lambda > 49.0 and E_gap > 3.914898 Ha ([secondary contract summary](https://qarena.ai/b/dfthcsos)). These bounds have not been independently checked against the executable verifier; do not hardcode them without checking SCORING_README.md and verifier code.
- Cost includes the entire block encoding, not only ANGLE circuits.

## Competition files

| Path | Purpose |
|---|---|
| verifiable_circuit_compilation.pdf | Companion paper (arXiv:2610.23832) |
| sample_submission/ | Reference submission scoring 1.0; contains invsqrt.kmb, dqi.kmb, dfthcsos/angle_k_0.kmb through angle_k_9.kmb and submission.npz |
| verifiers/ | Authoritative task verifiers and baseline generation scripts |
| verifiers/dfthcsos/SCORING_README.md | Detailed chemistry contract |
| kickmix/ | Simulator distribution (kickmix.so in the original dataset, built for Kaggle); add directory to sys.path if using that distribution |

The separate Verifiable Circuit Compilation Starter Kit dataset supplies a baseline chemistry submission workflow. The organizers announced a planned migration of kickmix to PyPI; verify the installed version and official metric environment before using it.

Zip the contents of sample_submission/ (not the enclosing directory) for a baseline submission. Both .kmb and .kmx circuit formats are accepted. See Evaluation.md for the archive schema.
