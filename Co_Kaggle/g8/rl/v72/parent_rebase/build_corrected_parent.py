"""Rebase frozen V72 inference onto the exact corrected V71 engineering parent.

This is not a refit or new calibration. The original evidence package is
immutable, including its original e119 integration builder and build receipt.
This builder explicitly checks *both* the new action-generation base and the
old, genuine model-training reference. It embeds precisely the previously
released learned runtime and weight payload, with an independent digest check.
"""
from pathlib import Path
import argparse
import base64
import gzip
import hashlib
import importlib.util
import json

CORRECTED_PARENT = '6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'
TRAINING_PARENT = 'e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
TRAINED_MODEL = '22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938'
HISTORICAL_NOTEBOOK = 'bbdef2fa390bd8aae36049712f8d12a1057ce7fd429da914cb3e85f382ac8f2f'
HISTORICAL_BUILD = 'e9bebfc0516a98d75c15c8e6bfbef7f5f7ba4993b331e154146e3960d0ef5e48'
HISTORICAL_MANIFEST = 'cf895870adaf919f593ebeac6b787e2bca907cbabf8219c0c8e4a412f0612437'
HISTORICAL_BUILDER = 'db3f6687230a256eaa2caf8020785170d11325ce06489243907821def105b504'
LEARNED_OVERLAY = '839db929975571bfbb8d6240a27ace5ad5119ad58e91824267fe37fd11967cd7'
MARKDOWN = '''# Version 72 · Learned room occupancy on corrected V71 (research only)

Independent occupancy replacement on the reviewed V71 storage correction.
Frozen occupancy weights and admission threshold were trained/calibrated on
historical V71 e119; the corrected V71 parent was not used for those results.
Engineering rebase only: no refit, no new independent score; not qualified for submission.
'''


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def require(condition, message):
    # These are integrity checks, not optimization-removable assertions.
    if not condition:
        raise ValueError(message)


def render(parent, artifacts):
    """Return deterministic notebook bytes and new, distinct build receipt."""
    parent, artifacts = Path(parent), Path(artifacts)
    require(sha(parent) == CORRECTED_PARENT, 'Not the exact corrected V71 parent')
    manifest_path = artifacts / 'PACKAGE_MANIFEST.json'
    require(sha(manifest_path) == HISTORICAL_MANIFEST, 'Wrong original evidence manifest')
    entries = {item['path']: item for item in json.loads(manifest_path.read_bytes())['files']}
    pins = {}

    def checked(rel, expected=None):
        path = artifacts / rel
        pin = entries[rel]
        actual = sha(path)
        require(actual == pin['sha256'] and path.stat().st_size == pin['bytes'], f'Historical evidence mismatch: {rel}')
        require(expected is None or actual == expected, f'Explicit digest mismatch: {rel}')
        pins[rel] = actual
        return path

    historical_builder = checked('integration/build_notebook.py', HISTORICAL_BUILDER)
    historical_build = checked('records/notebook_build.json', HISTORICAL_BUILD)
    historical_receipt = json.loads(historical_build.read_bytes())
    require(historical_receipt['base_v71_sha256'] == TRAINING_PARENT and
            historical_receipt['notebook_sha256'] == HISTORICAL_NOTEBOOK and
            historical_receipt['model_sha256'] == TRAINED_MODEL, 'Original experiment provenance mismatch')
    model_path = checked('records/model.json', TRAINED_MODEL)
    trained = json.loads(model_path.read_bytes())
    require(trained['training_reference_notebook_sha256'] == TRAINING_PARENT and
            trained['base_filter']['training_reference_notebook_sha256'] == TRAINING_PARENT,
            'Historical model must retain its genuine e119 training reference')
    require(trained['format'] == 'v72-filter-cross-fitted-reliability-v1' and
            not trained['calibration_admission_summary']['positive_coverage_calibration_gate'],
            'Wrong research-only frozen model or CAL qualification')

    # Import the exact original *helpers*, not its historical training-reference
    # route. The historical main() intentionally requires model/base identity.
    module_spec = importlib.util.spec_from_file_location('v72_historical_builder', historical_builder)
    legacy = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(legacy)
    integration = {name: checked('integration/' + name, pin) for name, pin in historical_receipt['source_hashes'].items()}
    runtime = checked('source/occupancy_model_v72.py', historical_receipt['learned_runtime_sha256'])
    events = checked('source/event_filter.py', historical_receipt['event_runtime_sha256'])
    count_filter = checked('source/occupancy_model_v72_filter.py', historical_receipt['filter_runtime_sha256'])
    reliability = checked('source/occupancy_model_v72_reliability.py', historical_receipt['reliability_runtime_sha256'])
    guarded = checked('integration/occupancy_model_v72_final_guarded.py', historical_receipt['final_runtime_sha256'])
    original_final = checked('source/occupancy_model_v72_final.py', historical_receipt['training_final_runtime_sha256'])
    guard_receipt = checked('integration/runtime_guard_correction.json', historical_receipt['corrected_runtime_receipt_sha256'])
    guard = json.loads(guard_receipt.read_bytes())
    for key, path in (('occupancy_model_v72.py', runtime), ('event_filter.py', events),
                      ('occupancy_model_v72_filter.py', count_filter), ('occupancy_model_v72_reliability.py', reliability),
                      ('occupancy_model_v72_final.py', original_final)):
        require(trained['source_hashes'][key] == sha(path), f'Original training runtime mismatch: {key}')
    require(trained['source_hashes']['occupancy_model.py'] == sha(integration['historical_count_runtime.py']) and
            trained['source_hashes']['spec.py'] == sha(integration['spec.py']) and
            trained['training_reference_feature_source_sha256'] == {
                'spec.py': sha(integration['spec.py']), 'features_physical.py': sha(integration['features_physical.py'])},
            'Original training feature/runtime identity mismatch')
    require(guard['model_sha256'] == TRAINED_MODEL and
            guard['original_runtime_sha256'] == sha(original_final) and
            guard['corrected_runtime_sha256'] == sha(guarded) and
            guard['admission_threshold'] == trained['admission_threshold'] and
            guard['original_resource_limits'] == trained['resource_limits'], 'Original engineering guard mismatch')

    # Reconstruct the frozen V72 occupancy tail using its historical helper
    # functions. Its independent pinned digest covers the complete code and
    # encoded model artifact, not just individual source files.
    strip = legacy.strip_source
    payload = legacy.artifact_payload(model_path, False)
    require(payload['opening_deployment_enabled'] is False, 'Opening hazard must remain diagnostic')
    encoded = base64.b85encode(gzip.compress(json.dumps(payload, separators=(',', ':'), allow_nan=False).encode(), mtime=0)).decode()
    historical = integration['historical_count_runtime.py'].read_text()
    event_src = strip(events, ('from occupancy_model import',))
    sources = [integration['spec.py'].read_text(),
               strip(integration['features_physical.py'], ('from spec import',)),
               integration['projection.py'].read_text(), historical[:historical.index('def normalized(p):')],
               strip(runtime, ('from spec import', 'from occupancy_model import')),
               event_src[:event_src.index('def count_transition(')],
               strip(count_filter, ('from spec import', 'from event_filter import', 'from occupancy_model_v72 import')),
               strip(reliability, ('from event_filter import', 'from occupancy_model_v72_filter import', 'from occupancy_model_v72 import')),
               strip(guarded, ('from occupancy_model_v72_filter import', 'from occupancy_model_v72_reliability import', 'from occupancy_model_v72 import')),
               strip(integration['learned_backend.py'], ('from occupancy_model_v72 import',)),
               'V72Backend=V72WholeRoomBackend\n',
               'import json,gzip,base64\nV72_ARTIFACT=json.loads(gzip.decompress(base64.b85decode('+repr(encoded)+')))\n',
               integration['occupancy_overlay.py'].read_text()]
    learned = '\n\n'.join(sources)
    require(digest(learned.encode()) == LEARNED_OVERLAY, 'Frozen V72 occupancy tail is not bit-identical')

    nb = json.loads(parent.read_bytes())
    cells = [c for c in nb['cells'] if c['cell_type'] == 'code' and 'class V71TankSafety' in ''.join(c['source']) and legacy.LEGACY_BLOCK in ''.join(c['source'])]
    require(len(cells) == 1 and nb['cells'][0]['cell_type'] == 'markdown', 'Unexpected parent notebook shape')
    cell = cells[0]
    upstream = ''.join(cell['source'])
    new_source = legacy.modify_upstream(upstream) + '\n\n' + learned
    compile(new_source, '<reconstructed V72>', 'exec')
    cell['source'] = new_source.splitlines(keepends=True)
    nb['cells'][0]['source'] = MARKDOWN.splitlines(keepends=True)
    notebook = json.dumps(nb).encode()
    receipt = {'scope': 'Engineering parent rebase only; no refit, recalibration, independent rerun or promotion.',
               'base_v71_sha256': CORRECTED_PARENT, 'model_training_reference_v71_sha256': TRAINING_PARENT,
               'historical_v72_notebook_sha256': HISTORICAL_NOTEBOOK,
               'historical_build_receipt_sha256': HISTORICAL_BUILD,
               'historical_package_manifest_sha256': HISTORICAL_MANIFEST,
               'model_sha256': TRAINED_MODEL, 'frozen_learned_overlay_sha256': LEARNED_OVERLAY,
               'notebook_sha256': digest(notebook), 'builder_sha256': sha(__file__),
               'artifact_pins': pins, 'calibration_gate_passed': False,
               'historical_results_apply_to_rebased_notebook': False}
    return notebook, receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True, help='Exact restored historical V72 package')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    receipt_path = a.out.with_suffix('.build.json')
    require(a.out.resolve() != a.parent.resolve() and not a.out.exists() and not receipt_path.exists(), 'Refuse to overwrite any artifact')
    result, receipt = render(a.parent, a.artifacts)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(result)
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
