"""Package the authorized inputs and generate the private Kaggle notebook."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import nbformat


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATE = "2026-12-07"
COMMON = HERE.parent / "common"
PILOT_SIZES = (367, 738, 730, 794, 914, 962)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def package(path):
    filenames = ("geometry.py", "polish.py", "certify_deltas.py", "score_official.py", "metric_v20.py",
                 "official_v20.ipynb", "LICENSE-APACHE-2.0.txt", "cpp/pressure.cpp")
    files = {f"autoresearch/common/{name}": COMMON / name for name in filenames}
    files.update({f"autoresearch/temp2/{name}": HERE / name for name in
                  ("search_gpu.py", "rigid_seeds.py", "relax.cu")})
    records = COMMON / "records" / DATE
    files.update({f"data/{name}": records / name for name in
                  ("submission_8.json", "submission_8_verified_sides.csv", "frontier_targets.csv")})
    files["data/submission_8.csv"] = ROOT / "submissions" / "submission_8.csv"
    with ZipFile(path, "x") as archive:
        for name, source in sorted(files.items()):
            archive.writestr(ZipInfo(name), source.read_bytes(), compress_type=ZIP_DEFLATED)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def notebook(archive_path, dataset, sizes, chains, rounds, scale, strategy="band"):
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    with ZipFile(archive_path) as archive:
        hashes = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    owner, slug = dataset.split("/", 1)
    model = nbformat.read(COMMON / "squares-in-squares-gpus.ipynb", as_version=4)
    text = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    model.metadata.pop("kaggle", None)
    model.nbformat_minor = 5
    model.cells = [
        text("# Squares in Squares Temp 2\n\n"
             "Screen packing perturbations on CUDA, then refine and verify improvements "
             "with the pinned Kaggle v20 metric. The verified submission 8 baseline is 22.078721631020564."),
        text("## Load the pinned search inputs"),
        code(f'''import hashlib
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
working = Path(os.environ.get("TEMP2_WORK", "/kaggle/working"))
if "TEMP2_BUNDLE" in os.environ:
    bundle = Path(os.environ["TEMP2_BUNDLE"])
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != {digest!r}:
        raise ValueError("The local input bundle has the wrong SHA-256")
    source = working / "input_bundle"
    source.mkdir(parents=True, exist_ok=True)
    with ZipFile(bundle) as archive:
        archive.extractall(source)
else:
    inputs = Path(os.environ.get("TEMP2_INPUTS", "/kaggle/input"))
    possible = (inputs / {slug!r}, inputs / "datasets" / {owner!r} / {slug!r})
    matches = {{p.resolve() for p in possible if (p / "data/submission_8.json").is_file()}}
    if not matches:
        matches = {{p.parents[1].resolve() for p in inputs.glob("**/data/submission_8.json")}}
    if len(matches) != 1:
        raise RuntimeError("Attach the private Temp 2 input dataset")
    source, = matches

for name, expected in {hashes!r}.items():
    if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input checksum changed for {{name}}")

sys.path.insert(0, str(source))
from autoresearch.temp2.search_gpu import run
'''),
        text("## Run the CUDA experiment"),
        code(f'''report = run(source / "data", working / "temp2_run", {tuple(sizes)!r},
             chains={chains}, rounds={rounds}, scale={scale}, strategy={strategy!r})
print(json.dumps(report, indent=2))
'''),
        text("## Read the results\n\n"
             "`trials.csv` records the CUDA screening and CPU refinement times for each puzzle. "
             "`candidate.csv` contains the groups that improved after v20 verification. "
             "`result.json` carries the baseline checksum and the score after merging accepted groups."),
    ]
    nbformat.validate(model)
    return model


def prepare(owner, batch, sizes, chains, rounds, scale, strategy):
    work = HERE / batch
    dataset_dir, notebook_dir = work / "dataset", work / "kernel"
    dataset_dir.mkdir(parents=True, exist_ok=False)
    notebook_dir.mkdir()
    dataset = f"{owner}/squares-in-squares-temp2-{batch}-inputs"
    title = f"Squares in Squares Temp 2 {batch}"
    kernel = f"{owner}/{title.lower().replace(' ', '-')}"
    archive_path = dataset_dir / "temp2_bundle.zip"
    digest = package(archive_path)
    write_json(dataset_dir / "dataset-metadata.json", {
        "title": f"{title} Inputs", "id": dataset, "licenses": [{"name": "unknown"}],
        "description": "Private experiment inputs for the project's Temp 2 packing search. The bundle contains the baseline and its verified side table, the search source, and the original Apache-2.0 Kaggle metric with its license.",
    })
    name = "temp2-gpu.ipynb"
    nbformat.write(notebook(archive_path, dataset, sizes, chains, rounds, scale, strategy), notebook_dir / name)
    write_json(notebook_dir / "kernel-metadata.json", {
        "id": kernel, "title": title, "code_file": name, "language": "python", "kernel_type": "notebook",
        "is_private": "true", "enable_gpu": "true", "enable_internet": "false",
        "dataset_sources": [dataset], "competition_sources": ["squares-in-squares"],
        "kernel_sources": [], "model_sources": [],
    })
    write_json(work / "run.json", {"dataset": dataset, "kernel": kernel, "input_sha256": digest,
                                    "sizes": list(sizes), "chains": chains, "rounds": rounds,
                                    "scale": scale, "strategy": strategy})
    print(f"Prepared {kernel} with private input {dataset}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--batch", default="pilot")
    parser.add_argument("--sizes", nargs="+", type=int, default=PILOT_SIZES)
    parser.add_argument("--chains", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--strategy", choices=("band", "rigid", "sweep"), default="band")
    args = parser.parse_args()
    if not args.batch.isascii() or not args.batch.isalnum() or len(args.batch) > 10:
        parser.error("batch must contain 1 to 10 ASCII letters or digits")
    if min(args.chains, args.rounds, args.scale) <= 0 or len(set(args.sizes)) != len(args.sizes):
        parser.error("use positive run settings and distinct puzzle sizes")
    prepare(args.owner, args.batch.lower(), args.sizes, args.chains, args.rounds, args.scale, args.strategy)
