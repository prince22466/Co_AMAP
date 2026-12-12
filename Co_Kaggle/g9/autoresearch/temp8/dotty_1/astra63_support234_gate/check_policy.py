from .policy import *
import json
proof=json.loads((Path(__file__).parent/'trial'/'receipt.json').read_text())
assert len(trips)==proof['triplets']
for t in trips:
    assert screen({i:'.285'for i in t})['excluded']
    assert screen({i:'.80'for i in t},keep207=True,keep2=True)['excluded']
assert not screen({203:'.4',204:'.1',123:'.1'})['excluded']
assert screen({203:'.4',204:'.1',123:'.1'},keep207=True)['excluded']
assert screen({8:'.7',14:'.7',132:'.7',222:'.7'},small=True)['excluded']
assert screen({8:'1',14:'1',30:'1',36:'1'},small=True)['excluded']
assert sum(204 in t for t in pairs[203])==32
print('triples and guard modes match')

