"""Generate an equivalent FeMoCo SOS factorization with smaller LCU norm."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import numpy as np


def rotate(source, destination, executable, sweeps):
    with np.load(source, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    w, offsets = arrays["W"].astype("<f8"), arrays["H2_I"].astype("<f8")
    augmented = np.concatenate((w, offsets[:, None]), axis=1)
    with tempfile.TemporaryDirectory() as work:
        inp, out = (Path(work) / filename for filename in ("in.bin", "out.bin"))
        augmented.tofile(inp)
        subprocess.run([executable, inp, out, *(str(s) for s in augmented.shape), str(sweeps)],
                       check=True)
        changed = np.fromfile(out, dtype="<f8").reshape(augmented.shape)
    # This augmented Gram certifies the coupled w and offset rotation and thus
    # preserves the chemistry operator, not just its rounded score.
    gram = lambda x: x @ x.transpose(0, 2, 1)
    np.testing.assert_allclose(gram(changed), gram(augmented), rtol=2e-10, atol=2e-11)
    lambda2 = lambda x: 0.25 * np.square(np.abs(x).sum(axis=1)).sum()
    print(f"lambda_h2 {lambda2(augmented):.12f} -> {lambda2(changed):.12f}")
    arrays["W"] = changed[:, :-1]
    arrays["H2_I"] = changed[:, -1]
    with open(destination, "xb") as f:
        np.savez_compressed(f, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--sweeps", type=int, default=8)
    args = parser.parse_args()
    rotate(args.source, args.destination, args.executable, args.sweeps)
