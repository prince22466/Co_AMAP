"""Small deterministic tests: full-arm relative reporting and cautious learner."""
import json, tempfile, os
from pathlib import Path
import numpy as np
from learner import evaluate,ridge
def main():
 with tempfile.TemporaryDirectory() as tmp:
    cwd=Path.cwd();os.chdir(tmp)
    try:
        p=Path('dose');p.mkdir();cs=[];rs=[]
        for i in range(9):
            c=f'synthetic_{i}'
            (p/(c+'.json')).write_text(json.dumps({'dose_context':[i*.1,1,1,0,0,0]}))
            cs.append(dict(case=c,segments={'full':{'steps':100,'delta':[1,1,-1,1],'changed':1}},strict=False))
            rs.append({'scenario':{'id':c,'climate':'ABC'[i//3]}})
        z=evaluate(dict(cases=cs),dict(records=rs))
        assert len(z['folds'])==3 and all(f['issued']==0 and f['train_active_pairs']==6 for f in z['folds'])
    finally:os.chdir(cwd)
 X=np.array([[0,1],[0,2],[0,3]],float);Y=np.ones((3,4))
 assert np.allclose(ridge(X,Y,X[0]),Y[0])
 print('2 learner checks passed')
if __name__=='__main__':main()
