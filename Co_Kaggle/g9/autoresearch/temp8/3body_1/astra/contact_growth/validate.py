import sys,json
from pathlib import Path
import numpy as np
from refit import checks
for f in sys.argv[1:]:
 p=np.loadtxt(f,delimiter=',',skiprows=1,ndmin=2);v=checks(p);print(f,len(p),[(k,r['reason'],(r['side'] or '-')[:18]) for k,r in v.items()],flush=True);Path(f+'.v20.json').write_text(json.dumps(v,indent=2)+'\n')
