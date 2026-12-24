"""Verify historical V71 learned tank evidence and restore literal UTF-8 parts.

No network, raw dataset, simulation, training or holdout access. The four
portable path aliases are verified against their published digests, separately
from immutable historical SHA pin records.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

HERE=Path(__file__).resolve().parent

def relative_path(value):
    p=PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Unsafe relative path in manifest')
    return HERE.joinpath(*p.parts)

def check(data, item):
    if len(data)!=item['bytes'] or hashlib.sha256(data).hexdigest()!=item['sha256']:
        raise ValueError(f'Artifact mismatch: {item["path"]}')
    data.decode('utf-8')
    return data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--unpack',action='store_true',help='Materialize missing exact large text files, never overwrite.')
    a=p.parse_args()
    raw=(HERE/'PACKAGE_MANIFEST.json').read_bytes()
    original=json.loads(raw); transport=json.loads((HERE/'TRANSPORT_MANIFEST.json').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==transport['original_manifest_sha256']
    aliases={x['path']:x for x in transport['path_aliases']}; large={x['path']:x for x in transport['large_text_payloads']}
    assert not set(aliases).intersection(large)
    for item in original['files']:
        path=relative_path(item['path'])
        if item['path'] in aliases:
            alias=aliases[item['path']]
            assert alias['historical_sha256']==item['sha256'] and alias['historical_bytes']==item['bytes']
            check(path.read_bytes(),{'path':item['path'],'bytes':alias['published_bytes'],'sha256':alias['published_sha256']})
        elif item['path'] in large:
            spec=large[item['path']]
            assert spec['sha256']==item['sha256'] and spec['bytes']==item['bytes']
            data=check(b''.join(check(relative_path(x['path']).read_bytes(),x) for x in spec['parts']),item)
            if path.exists():check(path.read_bytes(),item)
            elif a.unpack:
                with path.open('xb') as f:f.write(data)
                check(path.read_bytes(),item)
        else:check(path.read_bytes(),item)
    print(f"Verified {len(original['files'])} historical artifact identities: {len(aliases)} documented portable source aliases, {len(large)} exact large-text reconstructions. No raw data used.")

if __name__=='__main__':main()
