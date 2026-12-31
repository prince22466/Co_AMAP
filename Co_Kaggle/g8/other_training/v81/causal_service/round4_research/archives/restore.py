"""Restore and verify the round-four split ZIPs (standard library only)."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / 'manifest.json').read_text())

def sha(data):
    return hashlib.sha256(data).hexdigest()

for name, record in manifest['archives'].items():
    chunks = []
    for part in record['parts']:
        data = (ROOT / part['name']).read_bytes()
        if len(data) != part['bytes'] or sha(data) != part['sha256']:
            raise ValueError(f'Shard integrity error: {part["name"]}')
        chunks.append(data)
    data = b''.join(chunks)
    if len(data) != record['bytes'] or sha(data) != record['sha256']:
        raise ValueError(f'Archive integrity error: {name}')
    p = ROOT / name
    p.write_bytes(data)
    with zipfile.ZipFile(p) as z:
        if z.testzip() is not None:
            raise ValueError(f'ZIP integrity error: {name}')
        if name == 'V85_round4_code_public.zip':
            indexed = json.loads(z.read('MANIFEST.sha256.json'))
            for filename, digest in indexed.items():
                if sha(z.read(filename)) != digest:
                    raise ValueError(f'Code manifest error: {filename}')
    print(f'Verified {name}: {len(data)} bytes, SHA-256 {sha(data)}')
