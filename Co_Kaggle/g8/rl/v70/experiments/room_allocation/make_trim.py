import os
"""Experimental, distinct from occupancy classifiers: continuous room-level reheat trim."""
from pathlib import Path
import json,os
W=Path(__file__).parent
repo=Path(os.environ['CO_AMAP_ROOT'])
d=json.loads((repo/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb').read_bytes())
src=(W/'service.py').read_text().split('    def dispatch(')[0]
src=src.replace('self.room_departures=RoomDepartureBelief(); ','')
a=src.index('        pr=self.room_departures');b=src.index('            # Nearest rank',a)
src=src[:a]+'''        if now and people>0 and len(self.err70)>=19:
'''+src[b:]
src=src.replace('self.vac70=pr>V70_VACANCY_Q','self.vac70=True')
src+=(W/'reheat.py').read_text().split('class ReheatTrim:',1)[1].lstrip('\n')
for c in d['cells']:
 s=''.join(c['source'])
 if 'class TransferPolicy(' in s:c['source']=(s+'\n'+src).splitlines(keepends=True)
(W/'overlay_trim.py').write_text(src);(W/'candidate_trim.ipynb').write_text(json.dumps(d,indent=1)+'\n')
