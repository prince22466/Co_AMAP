"""Reproduce the 64 historical training/evaluation rows from the archived readout."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = {
    "cooling_readout.json": "7fc89d8b7082391cac4110cec160ccdf869f838e326ff28ee43195fe8edc0bd0",
    "cooling_panel.txt": "25975c02607b14f04c3360f22eeff1873ee9c8658df3ae7b3d8db511b5c9bfb4",
}


def extract():
    for name, digest in SOURCES.items():
        if hashlib.sha256((HERE / "archive" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"archive source changed: {name}")
    manifest = {}
    for line in (HERE / "archive/cooling_panel.txt").read_text().splitlines():
        case, scenario, date = line.split()
        manifest[case] = (scenario, date)
    source = json.loads((HERE / "archive/cooling_readout.json").read_text())
    rows = []
    for key, split in (("training", "train"), ("hold", "holdout")):
        for r in source["rows"][key]:
            scenario, date = manifest[r["case"]]
            if scenario != r["scenario"]:
                raise ValueError("archive manifest mismatch")
            layout, weather = scenario.split("/")
            rows.append(dict(split=split, case=r["case"], layout=layout, weather=weather,
                             date=date, tick=r["tick"], incumbent=r["inc"], challenger=r["alt"],
                             load=r["load"], x=r["x"], adv_10=r["y10"], adv_48=r["y"],
                             cold_steps_delta_48=r["cold"], hot_steps_delta_48=r["hot"]))
    if len(rows) != 64:
        raise ValueError("unexpected archive size")
    return rows


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check", action="store_true", help="compare against the committed input")
    opts = arg.parse_args()
    rows = extract()
    if opts.check:
        expected = [json.loads(line) for line in (HERE / "pairs.jsonl").read_text().splitlines()]
        if rows != expected:
            raise SystemExit("extracted rows differ from committed pairs")
        print(f"Verified {len(rows)} archived rows")
    else:
        for row in rows:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False))
