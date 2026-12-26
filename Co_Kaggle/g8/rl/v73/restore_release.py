"""Restore the canonical V73 FIT archive losslessly and verify all 46 payloads.

No network, package install, simulator, training, or holdout access.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

def check_bytes(path, expected):
    data = path.read_bytes()
    if len(data) != expected['size'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
        raise ValueError(f'Payload bytes differ: {path.name}')
    return data

def relative_path(root, value):
    p = PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Unsafe relative path in manifest')
    return root.joinpath(*p.parts)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unpack', action='store_true', help='Write only the missing canonical FIT receipt archive (never overwrite).')
    args = parser.parse_args()
    transport = json.loads((HERE/'results/transport-manifest.json').read_bytes())
    manifest_file = HERE/'PACKAGE_MANIFEST.json'
    manifest_bytes = manifest_file.read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest() == transport['original_manifest_sha256']
    original = json.loads(manifest_bytes)
    archive_path = relative_path(HERE, transport['canonical_path'])
    restored = b''.join(check_bytes(relative_path(HERE, item['path']), item) for item in transport['parts'])
    assert len(restored) == transport['size'] and hashlib.sha256(restored).hexdigest() == transport['sha256']
    for item in original['files']:
        p = relative_path(ROOT, item['path'])
        if p == archive_path and not p.exists():
            assert len(restored) == item['size'] and hashlib.sha256(restored).hexdigest() == item['sha256']
        else:
            check_bytes(p, item)
    if args.unpack and not archive_path.exists():
        with archive_path.open('xb') as f:
            f.write(restored)
        check_bytes(archive_path, transport)
    print(f"Verified {len(original['files'])} original payload files, including exact reassembled FIT archive; canonical archive {'present' if archive_path.exists() else 'not materialized (use --unpack)'}. No simulator or independent role accessed.")

if __name__ == '__main__':
    main()
