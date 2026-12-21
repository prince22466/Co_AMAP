"""Lossless FeMoCo compact basis expansion to probe official state-prep regimes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import evaluate_words, heuristic_costs, load_inputs
from precision_headroom import best_layout
from rebase_lookup import emit


def expand(d, target_b, bits, fill):
    r, b, c = d["w"].shape
    if target_b < b or bits < int(d["bits"]):
        raise ValueError("this exact transform only expands basis or precision")
    words = d["actual"] << (bits - int(d["bits"]))
    original = words[76:].reshape(r, b, 75)
    widened = np.zeros((r, target_b, 75), dtype=original.dtype)
    widened[:, :b] = original
    if fill == "last":
        widened[:, b:] = original[:, -1:]
    table = np.concatenate((words[:76], widened.reshape(-1, 75)))
    w = np.pad(d["w"], ((0, 0), (0, target_b-b), (0, 0)))
    u = reconstruct_u_vectors(table[76:] / (1 << (bits - 1)), d["tree_edges"]).reshape(r, target_b, 76)
    np.testing.assert_allclose(u[:, :b], d["u"], atol=5e-14, rtol=0.)
    assert (w[:, b:] == 0).all()
    return table, w, u


def provenance(p):
    return {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases", nargs="+", required=True, help="B:bits:fill; fill is zero or last")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with np.load(a.archive, allow_pickle=False) as dat:
        d = dict(dat)
    baseline = None
    result = dict(scope=__doc__, source=provenance(a.archive), cases=[])
    for case in a.cases:
        b, bits, fill = case.split(":")
        b, bits = int(b), int(bits)
        assert fill in {"last", "zero"}
        table, w, u = expand(d, b, bits, fill)
        r, _, c = w.shape
        data = load_inputs(dict(U=u, W=w, H2_I=w.sum(axis=1), H1_I=np.array(0.),
                                Hsym_lower=np.zeros(76*77//2)))
        met = evaluate_words(data, table, d["tree_edges"], bits)
        metrics = {k:float(met[k]) for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")}
        if baseline is None:
            baseline = list(metrics.values())
        else:
            np.testing.assert_allclose(list(metrics.values()), baseline, atol=2e-8, rtol=0, equal_nan=True)
        best, counts = best_layout(table, bits, (r, b, c))
        slots = emit(table, bits, best, a.out / case.replace(":", "-"))
        model = SpinFreeData_V1(r, b, c, 76, 10, bits)
        k = model.find_qroam_size_to_minimize_global_temp_ancilla((b-1).bit_length()+11)
        h = heuristic_costs(76, r, b, c, bits)
        assert h["toffoli"] + 2 * sum(s["toffoli"] for s in slots) == best["total_T"]
        report = dict(shape=[r,b,c], bits=bits, fill=fill, metrics=metrics, best=best,
                      tested_configs=counts, exact_slots=slots, official_heuristic=h, qroam_block=2**k)
        result["cases"].append(report)
        (a.out / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        print(b,bits,fill,metrics["error_2"],best["J"],best["angle_T_pass"],best["total_Q"],
              best["required_lambda_max"],best["proxy_lambda52"],flush=True)


if __name__ == "__main__":
    main()
