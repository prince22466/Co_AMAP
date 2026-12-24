from pathlib import Path
import json
W=Path(__file__).parent
n=json.loads((W/'candidate.ipynb').read_bytes())
src=(W/'overlay.py').read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):') [0]+(W/'service.py').read_text()
for c in n['cells']:
 s=''.join(c['source'])
 if 'class RoomDepartureBelief:' in s:
  assert (W/'overlay.py').read_text() in s
  c['source']=s.replace((W/'overlay.py').read_text(),src).splitlines(keepends=True)
(W/'candidate_service.ipynb').write_text(json.dumps(n,indent=1)+'\n');(W/'overlay_service.py').write_text(src)
