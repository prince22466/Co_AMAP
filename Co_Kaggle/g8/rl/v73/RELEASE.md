# Corrected-parent update: historical package versus current notebook

The canonical Version 73 notebook and builder now target the exact corrected V71 SHA `6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456`, with the original selected trained parameters transferred unchanged. [Current compatibility status and commands](README.md), [build receipt](results/corrected-parent-build-receipt.json), [focused tests](results/corrected-parent-tests.txt). No new simulator performance or acceptance claim.

The text below describes the **historical original e119 research package**. Its original 46-file package manifest and literal FIT receipt transport are preserved byte-for-byte, and the original source/parent/notebook are in immutable Git commit `3656b5a432b3fe1a9ccf0bc7fb514f456ce849a4`. The original historical `restore_release.py` verifies that old snapshot, including the old builder, README, test fixture and standalone notebook; it is not the verifier for the corrected canonical notebook. To reproduce the historical FIT replay exactly, make an isolated checkout/worktree of that pinned commit, run its `restore_release.py --unpack`, and follow its original commands. Do not edit the historical manifest or relabel its checkpoint parent to make it pass on the corrected snapshot. All original learned parameters/locks/results remain untouched; new corrected-parent artifact SHA and verification are reported separately.

---

# V73 release transport and verification

**Research only. The trained checkpoint did not qualify for calibration or acceptance.** Start with [the model, protocol, results and failure analysis](README.md). The independently stacked V73 branch extends only the selected V71 e119 notebook; it does not depend on V72 occupancy.

The published [original 46-file package manifest](PACKAGE_MANIFEST.json) preserves the exact artifacts. All original source, checkpoint, readable aggregate, data and notebook bytes are unchanged. The one large `results/fit-receipts.tar.gz` archive is stored as three binary pieces under `results/`. [Transport manifest](results/transport-manifest.json) records their SHA-256 and the exact canonical archive digest. Before running the data-only verification/reproduction instructions, run from the repository root:

```bash
python Co_Kaggle/g8/rl/v73/restore_release.py --unpack
```

This reconstructs the exact `results/fit-receipts.tar.gz` bytes and verifies every original payload, without overwriting existing files, network access, simulation, training or access to sealed data. The helper also verifies the package without writing if called without `--unpack`.

The selected notebook and zero-head template are deliberately separate. Source/build artifacts and the selected frozen checkpoint, the 64 synthetic FIT trajectory receipts (44,928 five-minute decisions), the FIT-only generated assets, and the isolated smoke evidence are preserved; CAL and independent final evaluation were never entered. Readable [long FIT comparison](results/long_fit_result.json) and [data-only replay receipt](results/portable-replay-verification.json) are included directly. Loss was **0.079055% higher** than V71 and 3 of 8 FIT cases failed the strict discomfort/room-tail condition; 10% was not achieved, and no score improvement or deployment safety is claimed.
