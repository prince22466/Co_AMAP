"""Rebuild current V72 on corrected V71; optionally reproduce historical e119 evidence."""
import argparse
import hashlib
import pathlib
import subprocess
import sys

CORRECTED_PARENT = '6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'
CORRECTED_NOTEBOOK = '4ce210457acdbc8d4f7fa502818e47f989853ce62a15c8c0937c62b52e6195cb'
CORRECTED_RECEIPT = '08713ba59864b3bc6026d61587d9513b7c6e86f2b02bff68e934a98230ad0d7b'
CORRECTED_BUILDER = 'a4f39aaf921078fce442e2c4dc438853c2c89b9c9b6f949bc1b01703087a8934'
HISTORICAL_PARENT = 'e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
HISTORICAL_NOTEBOOK = 'bbdef2fa390bd8aae36049712f8d12a1057ce7fd429da914cb3e85f382ac8f2f'
HISTORICAL_RECEIPT = 'e9bebfc0516a98d75c15c8e6bfbef7f5f7ba4993b331e154146e3960d0ef5e48'
HISTORICAL_BUILDER = 'db3f6687230a256eaa2caf8020785170d11325ce06489243907821def105b504'


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=pathlib.Path, required=True, help='Checkout with exact V71 notebook')
    parser.add_argument('--parent', type=pathlib.Path, help='Explicit exact V71 notebook, e.g. historical copy')
    parser.add_argument('--artifacts', type=pathlib.Path, required=True, help='Directory produced by verify_package.py --unpack')
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--historical-e119', action='store_true', help='Reproduce the original experimental notebook and receipt, not current V72')
    a = parser.parse_args()
    r, o = a.artifacts.resolve(), a.out.resolve()
    require(not o.exists() and not o.with_suffix('.build.json').exists(), 'Refuse to overwrite existing notebook or receipt')
    base = a.parent.resolve() if a.parent else a.repo.resolve()/'Co_Kaggle/g8/submissions/submission-nb - Version 71.ipynb'
    if not a.historical_e119:
        require(sha(base) == CORRECTED_PARENT, 'Current V72 requires the corrected V71 parent; historical evidence uses --historical-e119')
        builder = pathlib.Path(__file__).resolve().parent/'parent_rebase/build_corrected_parent.py'
        require(sha(builder) == CORRECTED_BUILDER, 'Corrected-parent builder digest mismatch')
        args = [sys.executable, '-B', str(builder), '--parent', str(base), '--artifacts', str(r), '--out', str(o)]
        expected_nb, expected_receipt = CORRECTED_NOTEBOOK, CORRECTED_RECEIPT
        label = 'Corrected-parent research notebook and build receipt'
    else:
        require(sha(base) == HISTORICAL_PARENT, 'Historical rebuild requires the exact original e119 V71')
        builder = r/'integration/build_notebook.py'
        require(sha(builder) == HISTORICAL_BUILDER, 'Historical builder digest mismatch')
        args = [sys.executable, '-B', str(builder), '--base', str(base), '--approved-v71-sha', HISTORICAL_PARENT,
                '--model', str(r/'records/model.json'), '--output', str(o),
                '--learned-runtime', str(r/'source/occupancy_model_v72.py'),
                '--learned-runtime-sha256', '330761da4dd3754077892c650acfacf1990de153f70130de2690c854d81e4f2c',
                '--filter-runtime', str(r/'source/occupancy_model_v72_filter.py'),
                '--event-runtime', str(r/'source/event_filter.py'),
                '--reliability-runtime', str(r/'source/occupancy_model_v72_reliability.py'),
                '--final-runtime', str(r/'integration/occupancy_model_v72_final_guarded.py'),
                '--runtime-guard-correction', str(r/'integration/runtime_guard_correction.json'),
                '--approved-runtime-guard-correction-sha', '1db2fd943ab663e41a41cb28869c3ec39819ba92dd876cdd60fc764ab5ea6d93']
        expected_nb, expected_receipt = HISTORICAL_NOTEBOOK, HISTORICAL_RECEIPT
        label = 'Historical e119 research notebook and build receipt'
    subprocess.run(args, check=True)
    require(sha(o) == expected_nb, 'Notebook reproduction digest mismatch')
    require(sha(o.with_suffix('.build.json')) == expected_receipt, 'Build receipt reproduction digest mismatch')
    print(f'{label} reproduced byte-identically.')


if __name__ == '__main__':
    main()
