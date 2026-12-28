"""Rebuild standalone Version 77 from byte-pinned Version 76."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUBS = HERE.parent.parent / 'submissions'
HASH = 'd57a4d15f30376e8aeb1dd1f4298648ecae141ee5722d60984c283f2e2af252f'
START = '        low, high = self.targets(baseline, now, soon, readings[2])'
END = '        self.response.pending = (intercept, air)\n        if self.adaptive_hvac'

def build(parent, output):
    raw = Path(parent).read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASH:
        raise ValueError('base is not the verified optimized Version 76 on main')
    book = json.loads(raw)
    src = ''.join(book['cells'][1]['source'])
    for needle, repl in [
        (START, START+'\n        self._v77_history.begin(dow, self.ctx_hod, readings[2], temperature, zone_outdoor, baseline.morning)'),
        (END, '        self._v77_history.commit(idle, self.response.gain, air, intercept, valves, zone_outdoor)\n'+END)]:
        if src.count(needle) != 1:
            raise ValueError('incorrect hook location or ambiguous base')
        src = src.replace(needle,repl)
    src += '\n\n'+(HERE/'opening.py').read_text(encoding='utf-8')
    compile(src,'Version 77','exec')
    book['cells'][0]['source'] = ['# Version 77: adaptive opening rebound\n',
        'Experimental overlay on optimized V76. Only public, past observations calibrate each building.\n',
        'No training run, hidden room labels, real-time rewards, or external files are required.\n']
    book['cells'][1]['source'] = src.splitlines(keepends=True)
    Path(output).write_text(json.dumps(book,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, default=SUBS/'submission-nb - Version 76.ipynb')
    p.add_argument('--out', type=Path, default=SUBS/'submission-nb - Version 77.ipynb')
    a = p.parse_args()
    build(a.base, a.out)
