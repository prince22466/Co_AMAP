Evaluation
Submissions are evaluated using the geometric mean of each task's improvement relative to a baseline.


Each task has a different loss function:

Task	Paper	Cost
invsqrt (Fusion Energy)	Benchmark I	
, where 
dqi (Combinatorial Optimization)	Benchmark II	
, where 
dfthcsos (Quantum Chemistry & Clean Energy)	Benchmark III	
, where 
where 
 is the qubit count and 
 the Toffoli count, both per shot. For dqi, 
 is an upper confidence bound on the decoder's failure rate. For dfthcsos, 
 and 
 cover the whole block encoding, not just the submitted ANGLE circuits, and any ANGLE circuit wider than 128 qubits is rejected.

Submission File
You must submit a zip archive containing the following files:

invsqrt.kmb or invsqrt.kmx
dqi.kmb or dqi.kmx
a folder named dfthcsos containing the circuits angle_k_0, angle_k_1, … angle_k_<n-1>, numbered from 0 with no gaps, each as .kmb or .kmx, plus submission.npz holding the factorization (U, W, H2_I, H1_I, Hsym_lower) and the Givens tree (tree_edges).
Scoring takes roughly 45 minutes.

You can review the full metric implementation here.
