# Signed path replacement: prospective synthetic test, v1

Frozen before generating or scoring any cases. No parameter tuning, target data,
actual fit, LP, or score prediction. A lower endpoint of a toy signed clearance
chain is not a full-square packing.

**Question.** The current direct wall-to-wall pin S→T (zero slack) breaks.
Which initially slack marked support lies on a new limiting path? The old pin
is removed before ranking. On the main samples every remaining S→T path crosses
exactly one marked link; the graph contains many competing links. A mark is
correct if on ANY path attaining the smallest allowable wall motion. Multiple
marks on a path are co-binding at onset, not temporally ordered. A disconnected
graph with no S→T path should return NONE.

**Data.** Observe a topologically sorted directed acyclic graph, distinguished
source S, sink T, marked row IDs, original slack s and unit signed normal n.
Rows have n=(1,m)/sqrt(1+m²); m drawn from [0,3/4,-3/4,4/3,-4/3].
Use g=s/n_x, in integer displacement ticks (one tick=10^-4 arbitrary units).
Positive marks: g=1+draw mod 32. Other edges: g=0 if an independent zero
draw mod 4 is zero, else 1+draw mod 32. Zero is an already closed contact.
For each index take the unsigned big-endian integer SHA-256 of UTF-8 string
"nextpath1/family/index/label/i"; decimal IDs without leading zeros. Labels
m,g,zero use edge ID i, u uses node ID i. Index starts at zero per family.
IDs are contiguous from zero; edges sorted by numeric (tail,head); node IDs
in topological order, S first and T last. Old pin not in this ID space.

**Frozen graph families.** Each chain below includes its terminal wall edges.

* fitcheck: 64 controls of size 8. S→A_i→B_i→T (i=0..2); middle links
  marked. Node order A then B, increasing index within each.
* braid: 256 holdouts of size 20, S→A[4]→B[5]→C[4]→D[5]→T.
  S connects to all A, all D connect to T. A_i→B_i,B_(i+1);
  C_i→D_i,D_(i+1); all 5×4 B→C links marked. Layer order, increasing
  index within each. No wraparound.
* ladder: 256 other holdouts of size 26. Three rails i=0..2, four stages
  j=0..3 per half. S connects to all L[0,i]; L[j,i]→L[j+1,i] along rails.
  At each stage j exactly one lateral rung L[j,j%3]→L[j,(j+1)%3].
  Order stages increasing, then rails (j,j+1,j+2) mod 3. Right half R is
  identical with edges and order reversed, T replacing S. All 3×3 L[3,i]
  →R[3,k] marked. Unlike the braid there are unequal path lengths.
* Separate exact unit tests (not in aggregate): disconnected sink; dangling
  cheap mark; two equal-total paths with different local cost; two marks in
  series both binding at same time; a cheaper local marked edge losing to
  the cheaper whole branch; and a hidden-drift counterexample. No skipping
  equalities or disconnected tests.

**Inputs hidden from both rankers.** Unit horizontal motion of node i entails
movement in direction (1,u_i); this sign convention uses compression as positive.
Wall u=0. Internal u=0 in fitcheck, sampled uniformly by draw mod 5 from
[0,1/4,-1/4,1/2,-1/2] in both holdouts. These latent responses deliberately
model unknown transverse accommodation after release; they are neither physical
predictions nor estimates of real data. They ensure the exact one-dimensional
identity can fail in validation without introducing trained features.

**Truth.** Enumerate every complete S→T path with exact rational arithmetic.
From delta_S=0, propagate along edge i→j the upper bound
delta_j ≤ [g + (1 + m*u_i)*delta_i]/(1 + m*u_j).
The smallest terminal bound wins; union all tied marked IDs. Each multiplying
factor is strictly positive, so taking the minimum at each node gives a jointly
attainable terminal bound. No numerical fitting or post-fit features.

**Decision rules.** After removing old pin, compute shortest total g from S
and to T in one forward and one reverse DAG sweep. At each marked edge i→j
form cost c=prefix[i]+g+suffix[j]; unreachable endpoints discarded in BOTH arms.
Treatment minimizes (c,g,ID); nearest-clearance control minimizes (g,c,ID).
Whole-path information is intentionally available for control ties. Same
candidate set, two edge scans and one identical lexicographic reduction over
marks per arm, no smoothing or reranking. Complexity O(|V|+|E|) on an ordered DAG.
Record end-to-end single-process CPU time and per-arm decision time (same
immutable prepared arrays, 64 repeated decisions per sample for timing only;
alternate order by case parity, no repeats as additional evidence). Cost identity
is the same operation budget, not an assertion of identical measured time.

**Gate.** 64/64 treatment matches on fitcheck, and BOTH unseen topologies must
each have ≥60% treatment top-1 accuracy, ≥15 percentage points over nearest,
and exact paired two-sided discordant-binomial p<.01. Count each case once,
even on ties. Report all four paired cells, count primary-key and truth ties,
number of paths, runtime, and failures even if gate misses. Neither passing nor
failing this artificial experiment is production validation. No real size,
optimizer, pose ingestion, or downstream inference authorized.
