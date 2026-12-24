# Separate shared multi-task state qualifier experiment

Freeze before any fresh campaign4 test read. Use the same prior-train-only +
fresh development source weighting, native top-one/top-two sampled proposal
sets, causal state/menu features and ragged-room arrays, crossed layout/city
folds, **nested** random-source probability calibration, support and cutoff
learning as TRAINING_PROTOCOL.md. Do not mix heldout campaigns into training.
This is a distinct prospective benchmark, not a post-test replacement for
the main state qualifier.

Unlike the main qualifier (binary encoder fitted before direct risk heads),
train a shared four-unit room encoder and global mapping jointly with four
outputs: qualification logit and actual normalized energy-cost, carbon and
discomfort deltas. Native learned margin prior offsets the qualification
logit. Scale component targets by their training-only source-weighted RMS;
optimize binary cross-entropy plus mean half-squared component error in those
units through the shared encoder. This leverages partial measured component
information even when the binary joint label is false. Use L2 penalties
10, 40, 160, component loss multipliers 0.5 or 2, native shortlist sizes 1/2.
All model weights learned from actual labels; grid predeclared, no city/room
rules. Fit and calibrate from development only. Select exactly as in the
main model: conservative guarded OOF compliant savings first, probability-
only OOF qualifying savings second, random OOF Brier and component error
next, simpler shortlist and stronger shrinkage on ties. If confidence
calibration has no compliant OOF gains in random coverage on two layouts,
abstain. Freeze model independently and compare both benchmarks on the test
without selecting a new one afterward. No policy promotion from 50-minute
outcomes without rebound/worst-room and full paired-episode safety evidence.
