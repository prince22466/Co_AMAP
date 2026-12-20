# FeMoCo candidate intake and independent full replay

This wrapper checks proofs around the unchanged FeMoCo76o113e verifier. It
does not fit, quantize, compile, or modify that verifier. Use it for candidates
that already passed the team's separate word preflight. A good preflight is
**not** a full verification result, and neither of these is a Kaggle result.

1. Produce a frozen directory containing one factorization as submission.npz
   and one contiguous angle_k_N.kmb or angle_k_N.kmx family. Record the
   actual reproduction command and handoff script(s).
2. Seal the candidate inventory (no scorer invocation).
3. Replay the original verifier CLI with no seed, salt, reduced shots, or
   altered data. Use a fresh receipt path. The historical comparison receipts
   are checked in at the pinned repository revision shown in the wrapper.

Example command shape (replace literal braces, paths and flags with the
candidate's real values):

    python intake.py seal <candidate-dir> --label <candidate> \
      --shape <R> <B> <C> --brot <width> --batch-size <J> \
      --recipe '<exact fit, quantize, and compile commands>' \
      --source <reproduction.py> --out <candidate>.manifest.json

    python intake.py replay <candidate-dir> --manifest <candidate>.manifest.json \
      --verifier <checkout>/Co_Kaggle/g10/competition_material/google-verifiable-quantum-circuit-compilation/dfthcsos \
      --site <trusted-extra-site-packages-if-needed> --out <candidate>.replay.json

Use Python 3.12 or later and installed NumPy, SciPy, and kickmix. Omit
--site if these packages are already available to your interpreter. The
verifier directory must include the full originally packaged reference,
not a Git LFS pointer. It and all candidate artifacts are hashed. The replay
copies candidate files to a fresh directory, invokes the pinned default
verifier, and records the observed register width, all default shots
64 × (76 + R × B), runtime versions, score factors, numeric score, and
its ratios versus S14 and the previous campaign best. Artifact roles and
generator commands in the manifest are provenance claims; the wrapper
does not execute them. The canonical submission hash in the official
result is distinct from the artifact-level file hashes in the manifest.

Exit codes: 0 is a full local PASS (not necessarily an improvement);
1 is a completed replay that was rejected; 2 is an intake/setup failure.
A record's comparison.passes_30x is meaningful only on a full PASS.

Quick receipt and regression checks without scoring new candidates:

    python test_intake.py <checkout> --hydrate

Omit --hydrate to skip only the large reference-file hash check.
