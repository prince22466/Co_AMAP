"""Cross sensitivity stride-4 angle grid with 16 parity locks per live window.

Run like Round 8 early_windows.py with its directory in PYTHONPATH. FLAGS:
--grid and --window independently enable the factors. Extra arguments are
passed unchanged to that experiment; use --lanes 16 in all four arms.
"""
import json
import sys
import numpy as np
import early_windows as ew

def install(grid,window,columns):
    stock_windows, stock_project = ew.windows, ew.project
    def select(words,weights,nlanes):
        if not window: return []
        locks = stock_windows(words,weights,nlanes)
        # Shared lock labels in both window arms. If both endpoints must
        # have even parity, only choose labels already consistent with that.
        return [v for v in locks if not (v[2] in columns and v[3] in columns)]
    def project(words,edges,bits,locks,rows):
        if not grid:
            return stock_project(words,edges,bits,locks,rows)
        # Same admissible coarse grid for both arms. Only constrain the
        # two-body rows; one-body words are regenerated after fitting.
        rows2=np.flatnonzero(rows>=len(edges)+1)
        out=words.copy()
        col=sorted(columns)
        coarse_ix=np.ix_(rows2,col)
        m=1<<bits
        w=out[coarse_ix]
        lower=(4*(w//4))%m; upper=(lower+4)%m
        choose_upper=(w%4>2)&ew.admissible(upper,bits) | (~ew.admissible(lower,bits))
        out[coarse_ix]=np.where(choose_upper,upper,lower)
        for v in locks:
            lo,hi,i,j,labels=v
            a=ew.select_rows(rows,lo,hi)
            want=np.asarray(labels)[(rows[a]-lo)>>ew.L]
            a=a[((out[a,i]^out[a,j])&1)!=want]
            if not len(a):continue
            local=out[a]
            importance=ew.importance(local,edges,bits)
            c=np.where(importance[:,i]<=importance[:,j],i,j)
            c[(rows[a]>=len(edges)+1)&np.isin(c,col)]=j if i in columns else i
            q=out[a,c]; plus=(q+1)%m; minus=(q-1)%m
            choose=ew.admissible(plus,bits)&(~ew.admissible(minus,bits) | (np.minimum(plus,m-plus)<=np.minimum(minus,m-minus)))
            out[a,c]=np.where(choose,plus,minus)
        assert ew.admissible(out,bits).all()
        assert not np.any(out[coarse_ix] % 4)
        return out
    ew.windows,ew.project=select,project

if __name__=="__main__":
    from pathlib import Path
    mask_idx=sys.argv.index("--mask")
    mask=Path(sys.argv[mask_idx+1]); del sys.argv[mask_idx:mask_idx+2]
    columns=set(json.loads(mask.read_text()))
    grid="--grid" in sys.argv; window="--window" in sys.argv
    for s in ("--grid","--window"):
        if s in sys.argv:sys.argv.remove(s)
    install(grid,window,columns)
    ew.main()
