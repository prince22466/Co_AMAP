# Evaluation

Sources: [competition overview](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview), [companion paper v1](https://arxiv.org/html/2610.23832v1), and official verifiers. This is a reconstructed specification, not an independently validated implementation of the official metric.

## Leaderboard objective

Let L_b be a valid candidate's cost and L_ref,b the official reference cost for benchmark b.

$$
S=\left(\prod_{b\in\{\mathrm{invsqrt},\mathrm{dqi},\mathrm{dfthcsos}\}}\frac{L_{\mathrm{ref},b}}{L_b}\right)^{1/3}.
$$

Maximize S; minimize each task cost. The official reference submission scores 1.0. Obtain reference costs from the actual metric rather than rounded paper estimates. Invalid submissions must be handled according to the official metric; do not substitute arbitrary finite penalties.

## invsqrt

Paper III.1.3:

$$
L_{\mathrm{invsqrt}}=QC,\qquad C=\mathrm{Toffolis}+T/4.
$$

Q is total circuit qubit count; C is mean per-shot Toffoli-equivalent cost, including synthesized rotations. Clifford rotations are free; T-angle rotations cost one T gate. For finer rotations, the paper uses the following T-gate estimate per rotation:

$$
0.56\log_2(1/\epsilon)+5.3,\qquad
\epsilon=\frac{\pi\min_x(\tau(x)-|\mathrm{error}(x)|)}{n_{\mathrm{rot}}}.
$$

Here tau(x) = 2^(-24)/sqrt(x) turns, error is circular phase error in turns and n_rot counts finer rotations. Use official accounting for rounding, zero rotations and exhausted margins. Every shot must pass the functional contract in Data.md.

## dqi

Paper v1 Eq. (45):

$$
L_{\mathrm{dqi}}=R(\varepsilon^+)Q^2T,\qquad
R(u)=\frac{\ln 2}{-\ln(1/2+2\sqrt{u})}.
$$

Q includes syndrome and workspace; T is the per-run Toffoli count including cleanup. The failure probability upper bound is one-sided Clopper–Pearson, not the empirical failure rate. For k failures among N=102400 shots, solve

$$
\sum_{j=0}^{k}{N\choose j}(\varepsilon^+)^j(1-\varepsilon^+)^{N-j}=2^{-128}.
$$

For k=N set the upper bound to 1. With zero failures,

$$
\varepsilon^+=1-2^{-128/N}\approx0.0008661.
$$

The repetition factor is then about 1.19. If the upper bound is at least 1/16, no finite cost is available. Use numerically stable binomial-tail inversion. Qubit reductions have quadratic leverage on cost.

## dfthcsos

Paper v1 Eqs. (58)–(65), Appendix A, and competition scoring summary:

$$
L_{\mathrm{dfthcsos}}=\lambda_{\mathrm{eff}}TQ,\qquad
\lambda_{\mathrm{eff}}=\sqrt{E_{\mathrm{gap}}(2\Lambda-E_{\mathrm{gap}})}.
$$

Lambda is LCU normalization, and E_gap = E_gs - E_SOS is the sum-of-squares energy gap, not an excitation gap. The paper requires 0 <= E_gap <= 2 Lambda. T and Q refer to the full block encoding; include black-box operations, controlled rotations, and forward/reverse traversals according to the official cost model. Individual ANGLE circuits wider than 128 qubits are rejected. See Data.md for Hamiltonian accuracy and numerical constraints.

The exact deployed metric, including chemistry energy estimation and numerical thresholds, must be checked against verifiers/dfthcsos/SCORING_README.md and the official metric notebook. The equations above alone do not establish local/official scoring parity.

## Submission archive

Submit one ZIP with this root layout:

    invsqrt.kmb
    dqi.kmb
    dfthcsos/
        angle_k_0.kmb
        ...
        angle_k_<K-1>.kmb
        submission.npz

Each circuit may instead use .kmx. ANGLE indices must start at zero and be consecutive. The NPZ contains factorization arrays U, W, H2_I, H1_I, Hsym_lower and tree_edges. Use official verifier/starter kit for array shapes, dtypes and semantics. Scoring was advertised as taking approximately 45 minutes.

## Local validation

Run the supplied verifier for each benchmark, record functional failures and resource counts, and reproduce the reference archive's score of 1.0 before trusting a local evaluator. Reduced-shot tests are screening tools only; they do not establish official acceptance. Pin verifier and simulator versions and retain the reference costs.
