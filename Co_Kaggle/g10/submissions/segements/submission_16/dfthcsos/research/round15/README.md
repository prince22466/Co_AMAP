# Round 15: a new initialization and the limits of lookup-only savings

**Verified full-size best: 1.843204× against S14.** The fifteenth complete bank costs 1,820,525,241.76, down 0.11728% from Round 14. The unchanged official verifier passed all 254,464 default shots. At this fitted encoding and fixed rest of the circuit, even making ANGLE free and removing its extra qubits leaves 264.33M cost: **2.36× over the 30× ceiling**. That is a bound for this fixed stack, not for fresh compact factorizations. See the [method](full/FIFTEENTH_PLANE.md) and [official receipt](full/fifteenth-official.json).

The compact experiments below use the original FeMoCo target. None meets the 20 mHa chemistry gate; their resource projections are not official scores.

* [All-new sparse orbital atlas](init/README.md). A forest initializer beats its matched star initializer and its exact lookup fits the scenario envelope; the attainable chemistry and span are still too limited. An orbital coordinate rotation tests the chemistry/resource trade.
* [Compiler-budget allocation](pareto/README.md). Compare cyclic and global dispatch against identical proposal slates. Test whether finer single-row proposals matter more than ranking the same coarse actions.
* [Rank bracket and moving-span bound](rank_bracket/README.md). More channels recover almost no error on unchanged geometry. Changing 56 physical orbital rows helped Round 14, but even its resulting geometry still needs at least 241 new packed-pair directions in an optimistic span relaxation.
