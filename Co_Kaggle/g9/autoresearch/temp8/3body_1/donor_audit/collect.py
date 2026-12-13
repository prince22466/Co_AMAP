"""Optional extraction from the frozen research trees. Never opens a pose CSV."""
import gzip
import json
from hashlib import sha256
from pathlib import Path
import re
import sys

ROOTS = ('research_astra_solver','research_astra_solver63',
         'research_astra_construction','research_astra_construction63')
# Reviewed scoreless receipts, in lexical order WITHIN each file.
# Require the content hash prefix and exactly this many triple records.
INDEX = {
    '16d844e38eafdc83': [104],           # channel105
    'cb8c3afc61abbd7b': [106],           # clamp106
    'a0ab9c5f01b010ea': [174],           # forcedlines175
    '77d078614525ae29': [122,9,9],       # homometry123: source and two isolated controls
    '28cce6a21707c4f0': [3]*8,           # portcycle3
    '756885447b5b5f3d': [11],            # porthold11
    '3d0d8e94b68bbf34': [174,174],       # shareddeficit175, NOT n175
    'd351e46d0baf4851': [148],           # sitepairs149
    'bf2ae1af3ef9cf53': [104,2],         # augment105 and its sealed copy
    '7ee7d260c9154431': [126,126,127,127,8,8,126,126,126,127,127],
    '72934d08b50661f7': [82]*5,          # index83, receipt
    '28b5ec4d09fa65e3': [82]*4,          # index83, search
    'da7a1cb908a75d18': [11,11,18,18]+[2]*6+[31]*12,  # material_ot
}
ROUTE = r'"(?:decimal|literal|raw|default|round_trip)"\s*:\s*\{[^{}\[\]]{0,400}\}'
TRIPLE = re.compile(r'\{\s*'+ROUTE+r'\s*,\s*'+ROUTE+r'\s*,\s*'+ROUTE+r'\s*\}')
LEAF = re.compile(r'\{[^{}\[\]]{0,1800}\}')
KEY = re.compile(r'"([A-Za-z0-9_]+)"\s*:')
ALLOW = {'decimal','literal','raw','default','round_trip','reason','outcome',
         'status','score','side','width'}


def value(item):
    if 'ok' not in [item.get(k) for k in ('reason','outcome','status')]:
        return None
    return [str(item.get('side',item.get('width'))),item.get('score')]


def extract(path, relative):
    data = path.read_bytes()
    sig = sha256(data).hexdigest()
    text = (gzip.decompress(data) if path.name.endswith('.gz') else data).decode()
    if '"ok"' not in text and '"reason"' not in text:
        return sig, [], 0
    rows = []
    pos = 0
    for hit in TRIPLE.finditer(text):
        keys = set(KEY.findall(hit[0]))
        if not (keys & {'width','side'}) or not keys <= ALLOW:
            continue
        x = json.loads(hit[0],parse_float=str,parse_int=str)
        name = next(k for k in ('decimal','literal','raw') if k in x)
        vals = [value(x[k]) for k in (name,'round_trip','default')]
        known = None
        if 'score' not in keys:
            if sig[:16] in INDEX:
                known = INDEX[sig[:16]][pos]
            pos += 1
        rows.append([known,*vals])
    if sig[:16] in INDEX:
        assert len(INDEX[sig[:16]]) == pos
    single = []
    if sig.startswith('5189b3a21b917c7e'):
        for hit in re.finditer(r'"(104|109|110)"\s*:\s*(\{[^{}\[\]]{0,400}\})',text):
            assert set(KEY.findall(hit[2])) == {'reason','side'}
            single.append([int(hit[1]),value(json.loads(hit[2])),None,None])
        assert len(single)==3
    # Guard the extraction coverage of flat status + width leaves; this
    # is intentionally NOT an inventory of untyped arrays or proposals.
    ok = 0
    for hit in LEAF.finditer(text):
        if '"ok"' not in hit[0]:
            continue
        keys = set(KEY.findall(hit[0]))
        if not (keys & {'width','side'} and keys & {'reason','status','outcome'}):
            continue
        if keys <= ALLOW and value(json.loads(hit[0])) is not None:
            ok += 1
    assert ok == sum(v is not None for row in rows+single for v in row[1:]), relative
    return sig, rows+single, len(single)


def scan(root):
    stats = {}
    files = []
    for name in ROOTS:
        count = leaves = 0
        all_files = sha256()
        for path in sorted((root/name).rglob('*')):
            p = path.relative_to(root).as_posix()
            if p.startswith('research_astra_solver63/donor_audit/'):
                continue
            if not path.is_file() or not re.search(r'\.jsonl?(?:\.gz)?$',path.name):
                continue
            sig,rows,n = extract(path,p)
            count += 1
            all_files.update((p+' '+sig+'\n').encode())
            if rows:
                files.append([p, sig, n, rows])
                leaves += 1
        stats[name] = [count, leaves, all_files.hexdigest()]
    return {'scanned':stats, 'files':files}


if __name__ == '__main__':
    data = json.dumps(scan(Path(sys.argv[1])),separators=(',',':')).encode()
    sys.stdout.buffer.write(gzip.compress(data,compresslevel=9,mtime=0))
