"""Record installed simulator dependencies (not unrelated software on the host)."""
import argparse
from importlib.metadata import PackageNotFoundError, distribution
import json
from pathlib import Path
import platform

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def snapshot(repo):
    pins = repo / "Co_Kaggle/g8/rl/p0/requirements-simulator.txt"
    requested = [Requirement(s) for s in pins.read_text().splitlines() if s and not s.startswith("#")]
    declared, resolved = {}, {}

    def record(name):
        key = canonicalize_name(name)
        if key in resolved:
            return resolved[key]
        try:
            d = distribution(name)
        except PackageNotFoundError:
            return None
        resolved[key] = d.version
        for line in d.requires or ():
            dep = Requirement(line)
            if dep.marker is None or dep.marker.evaluate({"extra": ""}):
                record(dep.name)
        return d.version

    for dep in requested:
        actual = record(dep.name)
        declared[dep.name] = {"official": str(dep.specifier), "installed": actual}
    # These are legitimate alternative/direct dependencies of the local collector.
    for name in ("opencv-python-headless", "tzdata", "packaging", "llvmlite"):
        record(name)
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
                system=platform.system(), machine=platform.machine(), libc=list(platform.libc_ver()),
                official_requirements=declared, resolved_simulator_dependency_versions=dict(sorted(resolved.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    a = p.parse_args()
    print(json.dumps(snapshot(a.repo), indent=2))
