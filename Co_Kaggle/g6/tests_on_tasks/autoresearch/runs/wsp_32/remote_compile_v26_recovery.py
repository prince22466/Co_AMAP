"""Add an edit-error recovery direction to V25 with a layer-matched random control."""

import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from recipe import KEY_PREFIX_FMT, compile_explicit


ROOT = Path("/content/wsp")
BASE = "V25_pure39_41_soft"
RECOVERY = "V23_top4_36err_39pt_40rep_41ver_sweet"
CONTROL_SEED = 31


def compile_adapters(out: Path) -> dict:
    v25 = ROOT / "harvest32/v25_matched39_41"
    v23 = ROOT / "harvest32/v23_sweetspot"

    baseline = load_file(str(v25 / f"fac_{BASE}.safetensors"))
    recovery = load_file(str(v23 / f"fac_{RECOVERY}.safetensors"))
    row, column = recovery["36.A"], recovery["36.B"]
    generator = torch.Generator().manual_seed(CONTROL_SEED)
    random_row = row[torch.randperm(row.numel(), generator=generator)]
    random_col = column[torch.randperm(column.numel(), generator=generator)]
    random_col = random_col * (2 * torch.randint(2, (column.numel(),), generator=generator) - 1)

    base_weights = load_file(str(v25 / "adapters" / f"{BASE}_candidate" / "adapter_model.safetensors"))
    compiled = []
    for control, factors in (("candidate", (row, column)), ("random", (random_row, random_col))):
        name = f"V26_recovery36_{control}"
        factors_path = out / f"fac_{name}.safetensors"
        save_file({**baseline, "36.A": factors[0], "36.B": factors[1]}, str(factors_path))
        destination = out / "adapters" / name
        metadata = compile_explicit(ROOT / "champion.zip", factors_path, destination, rank=1)
        weights = load_file(str(destination / "adapter_model.safetensors"))
        if any(not torch.equal(weights[key], value) for key, value in base_weights.items()):
            raise ValueError(f"{name} changed an existing V25 layer")
        added = {key for key in weights if key not in base_weights}
        prefix = KEY_PREFIX_FMT.format(layer=36)
        if added != {f"{prefix}.lora_A.weight", f"{prefix}.lora_B.weight"}:
            raise ValueError(f"{name} did not add exactly layer 36")
        compiled.append({"adapter": name, "sha256": metadata["adapter_sha256"], "control": control})

    manifest = {"baseline": f"{BASE}_candidate", "recovery_source": RECOVERY, "control_seed": CONTROL_SEED, "compiled": compiled}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    destination = ROOT / "harvest32/v26_recovery36"
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "v26"
        staged.mkdir()
        manifest = compile_adapters(staged)
        staged.rename(destination)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
