# n190: Six-vacancy contact grammar and stress-guided switches

**No score offer and no near-full compatible core.** Tested n190 at the strict sub-14 objective and at 13.992. No S13 centers, external placements, donor splices, or fixed phase racks are inputs. Units stay rigid throughout. Only the two saved partial assemblies are claimed as legal packings.

## Coordinate-free grammar

Use the 190 labels of a 14×14 array with six empty labels. The labels do not fix any center coordinates or trust windows. Each row or column orders its occupied labels; consecutive labels, including the pair on either side of a vacancy, must have one declared signed separating face. Its direction is the chosen tile's own longitudinal/transverse normal, not a global axis. Five hole configurations and three balanced pole fields give a smoothly varying bearing distribution on all labels. Three local face-owner rules choose which endpoint supplies the normal (smaller/larger folded tilt or alternating weave). This gives 45 full-count grammars with all 380 center coordinates free.

The field does not assert that a mathematical dislocation was physically found. It gives each missing label a ± source, derives an orientation weight q_i from the real/imaginary pole field or a skewed mixture, and parameterizes every bearing by tan(theta_i/2) = q_i t. Thus the topology is a transparent hypothesis about routing six vacancies across a whole-box contact network. It is not a reconstruction imported from any previous placement.

For each family, the earlier unit-spacing slice inequality excludes small t based on the **full orientation histogram**: sum_i (w_i−1)/(w_i+1) must be at least 190−13L, with w_i = cos|theta_i|+sin|theta_i|. This applies to every strict sub-14 layout; using L=14 on the right is a conservative necessary test. The walls at L=14 are likewise a relaxation of any strict sub-14 physical witness. As an illustration, one stress-released n190 model has 188 non-axis tiles, mean folded bearing 8.73 degrees and chord credit 11.63, enough for that necessary test. It still has severe physical conflicts: angular inventory alone does not rescue the grammar.

## Continuous stress proof

Write the signed face and wall inequalities as A(t)x ≤ b(t). Explicit center bounds are |x| ≤ R = (L−1)/2, with outward numerical guards. A nonnegative LP stress w gives the necessary bound

    wᵀ b(t) + R ||A(t)ᵀ w||_1 ≥ 0.

On a t interval, evaluate b and A and their derivatives at its midpoint. Each owner's angle derivatives, and the difference of each pair's angle derivatives, admit explicit absolute second-derivative bounds over the panel. Add their guarded Taylor remainders. The affine first-order part plus l1 norm is convex in the scalar t displacement, so only the two endpoint values need maximization. Negative upper bounds close the entire interval, not just the sampled midpoint. Below the interval's lower endpoint the independent bearing-budget inequality supplies the rejection. Angle differences stay in ±90 degrees, and the sign inside the absolute sine is fixed by the ordering of q labels.

**405 coarse LP solves:** all 45 grammars × nine bearing points give negative slack even at the relaxed L=14 walls. Then **123 guarded panels** cover the full admissible bearing arcs of eight leading, distinct grammars; all eight close, and the largest (least negative) certified upper is **−0.0006936607**. The other 37 are sampled negatives, not continuous exclusions. Independent replay recomputed each stored nonnegative stress from its archived weights, checked contiguous coverage, and cross-checked derivatives by symmetric finite differences on the actual n190 panel families. This is a conservative floating-point certificate, not a directed-rounding interval implementation.

## Where the six vacancy ports fail

At the best sampled unreleased point, **56.6%** of normalized stress sits on the longitudinal through-chain of one untouched 14-label column. Other leading variants put most weight on two complete rows or a different full column. This is a diagnosis of the contact network, not a proof about all possible migrating defects.

Three distinct leading families were given 12 adjacent-vacancy releases or 12/24 stress-guided releases, at both widths. A release discards that specified separating row outright: this is **more generous than any particular reassignment of its face**, but does not model all actual collisions. The greedy stress-guided sequence solves the same full-label LP after each removed edge and logs where the stress migrates. Across seven bearing points per release branch, those looser LPs often have positive slack. All **100** constructive center reconstructions still had **86–298 actual SAT overlaps**. Even the least severe layout's worst separating-axis shortfall exceeded **0.608**. The full 190-label relaxed objective is not an achievable packing count.

Taking compatible subsets without any nonlinear polish yields two legal lower witnesses: **138 at 13.9998104064**, and **138 at 13.9918103993**. Both independently pass direct decimal, Python float strings, pandas default, and pandas round-trip under pinned v20. The compatible-subset selection is greedy; these counts do not bound all other assignments or all physically legal completions.

**Stop criterion applied:** The unchanged grammar is closed over the certified arcs, and deleting up to 24 strategically selected constraints did not produce even a nearly compatible full-count layout. Do not send these overlapping LP solutions to a numerical fitting lane. A useful next design has to replace through-chain adjacency with a genuinely nonlocal interleaving and preserve compatibility, rather than merely unhooking more local faces. Require an independently compatible 190-tile contact preflight (or a full-count LP with few, tightly guarded conflicts) before assigning fit compute. Nothing here rules out n190 in a different topology.

## Replay

From the G9 project root with the pinned v20 scorer:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n190-grammar
    python -m autoresearch.temp8.dotty_1.ultra_190_grammar.grammar "$R/verified"
    python -m autoresearch.temp8.dotty_1.ultra_190_grammar.switches "$R/verified/screen.json" "$R/release_run"
    python -m autoresearch.temp8.dotty_1.ultra_190_grammar.audit "$R/verified/panels.json" "$R/release_run" "$R/audit.json"

NumPy, SciPy (HiGHS), pandas, the shared autoresearch scorer, and shared strike-module SAT helpers are used. Primary evidence: verified/screen.json, verified/panels.json.gz, verified/audit.json, and release_run/report.json.gz with the two assembly_138 lower CSVs. The archived audit uses the saved panel weights and does not need to rediscover the same LP dual optimum.

To audit archived instead of regenerated data, decompress the two reports
first. The parent replay independently rechecked all 123 panel stresses and
both four-parser layouts.
