"""One-time continuation from persisted two completed calls. No repeated LP."""
import json,sys,resource
from pathlib import Path
import contract
resource.setrlimit(resource.RLIMIT_CPU,(45,45))
partial=json.loads(Path('crossed_after_two.json').read_text())
assert list(partial['arms'])==['crossed']
orig=contract.solve
used=[]
def select(z,ids,M,b,lower):
    index=len(used)
    key='relaxed' if lower else 'guarded'
    assert index<4 and index%2==int(lower)
    used.append(key)
    if index<2:
        print('saved output only:',key,flush=True)
        return partial['arms']['crossed'][key]
    print('remaining call',index+1,flush=True)
    return orig(z,ids,M,b,lower)
contract.solve=select
contract.main(sys.argv[1],Path(sys.argv[2]))
