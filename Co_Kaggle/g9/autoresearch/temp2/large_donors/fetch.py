"""Read and verify large published certificates for the translated crop search."""

from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen


WORK = Path(__file__).parent
REVISION = "b637e6cf59c23781c813e8442bfdccb5aa5f3954"
ROOT = f"https://raw.githubusercontent.com/Mishapolk/square-packing-records/{REVISION}"


def get_certificate(job):
    n, record, checksum = job
    name = record["certificate"].rsplit("/", 1)[-1]
    path = WORK / "certificates" / name
    verified = path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum
    if not verified:
        with urlopen(f"{ROOT}/{record['certificate']}", timeout=30) as reply:
            data = reply.read()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Certificate checksum mismatch for n={n}")
        path.write_bytes(data)
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]
    size, side = rows[0]
    if int(size) != n or len(rows) != n + 1 or Fraction(side) != Fraction(record["bound"]):
        raise ValueError(f"Certificate differs from the index for n={n}")
    poses = [(float(Fraction(x)), float(Fraction(y)), 2 * math.atan(float(Fraction(t))))
             for x, y, t in rows[1:]]
    return n, record, checksum, poses


def run():
    index = json.loads((WORK / "manifest.json").read_bytes())["witnesses"]
    hashes = {path: digest for digest, path in
              (line.split() for line in (WORK / "SHA256SUMS").read_text().splitlines() if line.strip())}
    sizes = {}
    for key, record in index.items():
        n = int(key)
        if 1000 < n <= 1600:
            binned = round(float(record["rounded_up"]), 8)
            if binned not in sizes or n > sizes[binned][0]:
                sizes[binned] = n, record
    jobs = []
    for n, record in sorted(sizes.values()):
        checksum = hashes[record["certificate"]]
        if checksum != record["certificate_sha256"]:
            raise ValueError(f"Published checksums disagree for n={n}")
        jobs.append((n, record, checksum))

    (WORK / "certificates").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        donors = list(pool.map(get_certificate, jobs))
    with ((WORK / "donors.txt").open("w", encoding="ascii") as output,
          (WORK / "sources.csv").open("w", newline="", encoding="utf-8") as source_table):
        writer = csv.writer(source_table)
        writer.writerow(("n", "bound", "credit", "certificate", "sha256"))
        for n, record, checksum, poses in donors:
            output.write(f"{n}\n")
            output.writelines(f"{x:.17g} {y:.17g} {angle:.17g}\n" for x, y, angle in poses)
            writer.writerow((n, record["rounded_up"], record["credit"],
                             f"{ROOT}/{record['certificate']}", checksum))
    print(f"Verified and decoded {len(donors)} certificates")


if __name__ == "__main__":
    run()
