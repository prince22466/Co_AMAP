"""P24 cold-start transfer from gateway-visible building geometry.

The donor bank is fitted offline on named training cases. Runtime matching uses
no scenario name, weather station, future data, reward, or private simulator state.
An optional building exclusion supports strict grouped evaluation.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np


# One unit per coordinate denotes an ordinary, not arbitrarily rare, change:
# 2x rooms, 2x mean room size, 0.1 wall fraction, 0.1 external exposure,
# 0.2 plan aspect, 2x zones per AHU, and 2x floor count.
SCALES = np.array([math.log(2), math.log(2), 0.10, 0.10, 0.20, math.log(2), math.log(2)])
MAX_DISTANCE = 1.75
PARAMS = {
    # name: cold-start P23 reference, minimum, maximum
    "gain_ratio": (1.0, 0.5, 2.0),
    "memory": (0.53, 0.30, 0.78),
    "ua_env": (0.0015, 0.0, 0.020),
    "slab_coupling": (0.035, 0.0, 0.14),
}


@dataclass(frozen=True)
class Fingerprint:
    features: tuple[float, ...]
    layout_id: str


@dataclass(frozen=True)
class TransferPrior:
    gain: np.ndarray
    memory: float
    ua_env: float
    slab_coupling: float
    model_weights: np.ndarray
    strength: float
    neighbors: tuple[str, ...]


def fingerprint(baseline, zones):
    """Fingerprint one plan using the same metadata available at deployment.

    The map uses 0 for room cells, 1 for walls, and 2 for exterior.
    Missing/invalid geometry means no transfer; action shapes alone are not
    evidence that two buildings have similar thermal dynamics.
    """
    meta = getattr(baseline, "building_meta_data", {})
    try:
        grid = np.asarray(meta.get("zone_map"))
        floors = float(meta.get("num_floors", 1))
        n_zones, n_ahus = len(zones), len(baseline.ahus)
    except (AttributeError, TypeError, ValueError):
        return None
    if (grid.ndim != 2 or not grid.size or not n_zones or not n_ahus
            or not math.isfinite(floors) or floors < 1
            or grid.dtype.kind not in "biuf" or not np.isin(grid, (0, 1, 2)).all()):
        return None

    room = grid == 0
    n_room = int(room.sum())
    if not n_room:
        return None
    wall = grid == 1
    # Count walls directly exposed to the perimeter or adjacent to exterior.
    outside = np.pad(grid == 2, 1, constant_values=True)
    beside_outside = outside[:-2, 1:-1] | outside[2:, 1:-1] | outside[1:-1, :-2] | outside[1:-1, 2:]
    y, x = grid.shape
    digest = hashlib.sha256(f"{y}x{x}:".encode())
    digest.update(grid.astype(np.uint8, copy=False).tobytes())
    return Fingerprint(
        (
            math.log(n_zones),
            math.log(n_room / n_zones),
            int(wall.sum()) / n_room,
            int((wall & beside_outside).sum()) / n_room,
            min(y, x) / max(y, x),
            math.log(n_zones / n_ahus),
            math.log(floors),
        ),
        digest.hexdigest(),
    )


@dataclass(frozen=True)
class _Donor:
    building: str
    layout_id: str
    features: tuple[float, ...]
    values: tuple[float, ...]
    weights: tuple[float, ...]
    samples: int

    @classmethod
    def from_record(cls, row):
        building = row["building"]
        layout_id = row["layout_id"]
        features = tuple(map(float, row["features"]))
        values = tuple(float(row["parameters"][k]) for k in PARAMS)
        weights = tuple(map(float, row["model_weights"]))
        samples = row["samples"]
        if (not isinstance(building, str) or not building
                or not isinstance(layout_id, str) or len(layout_id) != 64
                or any(c not in "0123456789abcdef" for c in layout_id)
                or len(features) != len(SCALES) or not all(map(math.isfinite, features))
                or len(weights) != 4 or not all(0 <= w <= 1 for w in weights)
                or not math.isclose(sum(weights), 1.0, abs_tol=1e-7)
                or type(samples) is not int or samples < 1
                or any(not lo <= val <= hi
                       for val, (_, lo, hi) in zip(values, PARAMS.values(), strict=True))):
            raise ValueError(f"Invalid P24 donor record: {building!r}")
        return cls(building, layout_id, features, values, weights, samples)


class DonorBank:
    """Immutable building-grain archive, shared safely across episode instances."""

    def __init__(self, payload, *, k=3):
        if payload.get("schema_version") != 1 or type(k) is not int or k < 1:
            raise ValueError("Invalid P24 donor bank schema or neighbor count")
        self.donors = tuple(_Donor.from_record(row) for row in payload["donors"])
        if (len({d.building for d in self.donors}) != len(self.donors)
                or len({d.layout_id for d in self.donors}) != len(self.donors)):
            raise ValueError("P24 donor bank must contain one record per building/layout")
        self.k = k

    @classmethod
    def from_json(cls, path, *, k=3):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), k=k)

    def initial_estimate(self, baseline, zones, default_gain, *, exclude_buildings=()):
        """Return P23 defaults shrunk toward historical neighbors, or None.

        A fixed 0.5 cap prevents the bank from dominating episode initialization.
        Very distant, weakly observed, or disagreeing contributors have less
        effect. P23's own causal per-zone updates run immediately thereafter.
        """
        target = fingerprint(baseline, zones)
        if target is None:
            return None
        excluded = set(exclude_buildings)
        candidates = []
        for donor in self.donors:
            if donor.building in excluded or donor.layout_id == target.layout_id:
                continue
            delta = (np.asarray(donor.features) - target.features) / SCALES
            distance = float(np.sqrt(np.mean(delta ** 2)))
            if distance < MAX_DISTANCE:
                evidence = min(1.0, donor.samples / 48.0)
                weight = evidence * math.exp(-0.5 * distance ** 2) * (1.0 - distance / MAX_DISTANCE)
                candidates.append((distance, donor.building, weight, donor))

        if not candidates:
            return None
        selected = sorted(candidates)[:self.k]
        donors = [row[3] for row in selected]
        weights = np.array([row[2] for row in selected])
        values = np.array([donor.values for donor in donors])
        mean = np.average(values, axis=0, weights=weights)
        spread = np.ptp(values, axis=0) / np.array([hi - lo for _, lo, hi in PARAMS.values()])
        strength = 0.5 * float(weights.max()) / (1.0 + 2.0 * float(np.mean(spread)))
        defaults = np.array([d for d, _, _ in PARAMS.values()])
        ratio, memory, ua_env, slab = defaults + strength * (mean - defaults)
        averaged = np.average([d.weights for d in donors], axis=0, weights=weights)
        probabilities = (1.0 - strength) * 0.25 + strength * averaged
        return TransferPrior(
            gain=np.clip(np.asarray(default_gain, dtype=float) * ratio, 0.07, 1.3),
            memory=float(memory), ua_env=float(ua_env), slab_coupling=float(slab),
            model_weights=probabilities, strength=strength,
            neighbors=tuple(d.building for d in donors),
        )
