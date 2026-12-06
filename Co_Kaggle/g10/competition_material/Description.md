Overview
Quantum computers promise exponential speedups for some of science’s toughest challenges, but current hardware is limited by qubit counts and gate errors. Quantum error correction can overcome those errors, but it adds substantial overhead to every qubit and gate an algorithm uses. Making fault-tolerant quantum algorithms practical therefore depends on compressing the circuits that implement them.

In this competition, you’ll use AI agents and algorithmic insights to optimize quantum circuits for real-world bottlenecks in fusion energy, combinatorial optimization, and quantum chemistry—bringing practical quantum applications closer to reality.


Description
The gap between theoretical quantum algorithms and practical quantum advantage often comes down to circuit size. Many high-impact algorithms rely on complex subroutines that require far more gates and qubits than near-term hardware can support. Shrinking these bottleneck subroutines directly reduces the hardware needed to run the full algorithm.

Historically, domain experts have optimized these circuits by hand, publishing incremental improvements one paper at a time. While verifying general quantum circuits is intractable on classical computers, many of the costliest fault-tolerant subroutines can be written as kickmix circuits—built from reversible classical logic, diagonal phase gates, and measurement-based uncomputation. As detailed in our companion paper, Leveraging verifiable structure in quantum circuits to find more efficient compilations with agentic AI, our new open-source kickmix library in Qualtran can build and fuzz-test circuits with tens of millions of gates on classical inputs in seconds.

Rather than training on a traditional dataset, you will use AI coding agents, classical optimization, and algorithmic insights in a closed verification loop to find smaller, faster circuit compilations—including smart approximations within each benchmark’s accuracy bounds. No quantum physics background or quantum hardware is required. Your submissions will target three real-world bottlenecks:

Fusion Energy (1/√x Phasing): Compressing fixed-point inverse-square-root circuits for pairwise Coulomb interactions used to model alpha-particle stopping power in warm dense plasmas during inertial confinement fusion (PNAS 2024).
Combinatorial Optimization (Decoded Quantum Interferometry): Optimizing reversible Reed–Solomon syndrome decoders for Decoded Quantum Interferometry (DQI) on the Optimal Polynomial Intersection problem over finite fields (Nature 2025, arXiv:2510.10967).
Quantum Chemistry & Clean Energy (Hamiltonian Block Encoding): Co-optimizing classical tensor factorizations, Givens rotation trees, and quantum lookup tables (QROMs) to simulate FeMoCo—the biological catalyst behind nitrogen fixation, where industrial fertilizer production consumes ~2% of global energy (PNAS 2017, PRX 2025).
Could we get more out of a quantum computer simply by asking it to do less? We invite you to help us answer that question.
