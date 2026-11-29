"""Replay full greedy tool calls with a fixed attention bias to existing source."""

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers.models.gemma4 import modeling_gemma4

from build_v21_disjoint_corpus import parse_gemma4_call
from remote_v31_measured_repair import CHAMPION_SHA, LAYER, load_replay
from remote_v40_source_attention import BIAS, shifted_query


MAX_TOKENS = 1024
ARMS = ("champion", "source", "matched")


def generate(replay, tokenizer, tokens, span, amount=BIAS):
    model = replay.model
    layer = replay.layer.self_attn
    registry = modeling_gemma4.ALL_ATTENTION_FUNCTIONS
    get_interface = registry.get_interface
    ids = torch.tensor([tokens], device=model.device)
    observations = []
    stops = tokenizer.convert_tokens_to_ids(["<tool_call|>", "<turn|>"])
    model_eos = model.generation_config.eos_token_id
    eos_ids = set(stops + ([model_eos] if isinstance(model_eos, int) else list(model_eos or ())))

    def resolve(*args, **kwargs):
        native = get_interface(*args, **kwargs)

        def modified(module, query, key, value, mask, **kwargs):
            output, weights = native(module, query, key, value, mask, **kwargs)
            if module is layer and span is not None:
                expected_keys = len(tokens) + len(observations)
                if key.shape[-2] != expected_keys:
                    raise ValueError("The final query lost its complete cached token history")
                delta, masses = shifted_query(module, query, key, value, mask, span, amount,
                                              track_masses=not observations)
                output = output.clone()
                output[:, -1:] = (output[:, -1:].float() + delta).to(output.dtype)
                observations.append(masses)
            return output, weights

        return modified

    with patch.object(registry, "get_interface", new=resolve):
        sequence = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True,
                                  do_sample=False, eos_token_id=sorted(eos_ids), pad_token_id=tokenizer.pad_token_id,
                                  max_new_tokens=MAX_TOKENS, disable_compile=True, return_dict_in_generate=False)
    new_tokens = sequence[0, len(tokens):].tolist()
    if not new_tokens or (span is not None and len(observations) != len(new_tokens)):
        raise ValueError("The intervention did not visit every generated token")
    text = tokenizer.decode(new_tokens, skip_special_tokens=False)
    action, arguments = parse_gemma4_call(text)
    complete_call = new_tokens[-1] == stops[0] and action is not None
    return {"action": action, "arguments": arguments, "complete_tool_call": complete_call,
            "reached_token_cap": len(new_tokens) == MAX_TOKENS and new_tokens[-1] not in eos_ids,
            "generated_tokens": new_tokens, "text": text,
            "biased_queries": len(observations), "first_query_attention_mass": observations[0] if observations else None}


def ensure_zero_bias(replay, tokenizer, row, original):
    zero = generate(replay, tokenizer, row["tokens"], row["source_span"], 0.0)
    if zero["generated_tokens"] != original["generated_tokens"]:
        raise ValueError("The zero-bias control changed the complete greedy tool continuation")


@torch.inference_mode()
def run(fixture, sha, destination):
    tokenizer, _, _, _, replay = load_replay()
    report = {"adapter_sha256": CHAMPION_SHA, "fixture_sha256": sha, "layer_index": LAYER, "bias": BIAS,
              "decode_cap": MAX_TOKENS, "zero_bias_control_match": False, "results": []}
    partial = destination.with_suffix(".partial.json")
    for row in fixture["rows"]:
        for arm in ARMS:
            start = time.monotonic()
            span = None if arm == "champion" else row[arm + "_span"]
            result = generate(replay, tokenizer, row["tokens"], span)
            if not report["zero_bias_control_match"] and row["cohort"] == "working_edit" and arm == "champion":
                ensure_zero_bias(replay, tokenizer, row, result)
                report["zero_bias_control_match"] = True
            result.update(arm=arm, issue=row["issue"], cohort=row["cohort"],
                          generation_seconds=round(time.monotonic() - start, 3))
            report["results"].append(result)
            partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"issue": row["issue"], "arm": arm, "action": result["action"],
                              "tokens": len(result["generated_tokens"]), "complete": result["complete_tool_call"]}),
                  flush=True)
    # Keep the checkpoint available when the controller sees its deadline near completion.
    destination.write_bytes(partial.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    packed = args.fixtures.read_bytes()
    if hashlib.sha256(packed).hexdigest() != args.sha or transformers.__version__ != "5.13.1":
        raise ValueError("Expected pinned replay fixture and Transformers implementation")
    fixture = json.loads(gzip.decompress(packed))
    run(fixture, args.sha, args.output)


if __name__ == "__main__":
    main()
