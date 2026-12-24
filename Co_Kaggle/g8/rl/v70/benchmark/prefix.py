"""Read completed *development* trace rows during a running episode, never as a full result."""
import argparse,csv,io,json,math,sys,zlib
from pathlib import Path
from statistics import mean
HERE=Path(__file__).resolve().parent
def read_trace(dd):
    p=json.loads((dd/'progress.json').read_text())
    if p['case'] not in json.loads((HERE/'panel.json').read_text())['dev']: raise ValueError('development traces only')
    dec=zlib.decompressobj(16+zlib.MAX_WBITS)
    data=dec.decompress((dd/'trace.csv.gz').read_bytes()).decode('utf-8')
    data=data[:data.rfind('\n')+1]
    return p, list(csv.DictReader(io.StringIO(data)))
def get(dd,n):
    p,rows=read_trace(dd)
    if n:rows=rows[:n]
    if not rows:return {'scenario':p['case'],'written_trace_rows':0,'status':'buffered; no completed rows yet'}
    if any(int(r['step'])!=i for i,r in enumerate(rows)): raise ValueError('broken step sequence')
    totals={k:mean(float(v[k]) for v in rows) for k in ('energy','carbon','comfort','reward')}
    loss=-totals.pop('reward'); totals['loss']=loss
    if not math.isclose(sum(totals[k] for k in ('energy','carbon','comfort')),loss,rel_tol=1e-7,abs_tol=1e-8): raise ValueError('component discrepancy')
    return {'scenario':p['case'],'available_prefix_steps':len(rows),'status':'DEV DIAGNOSTIC, not full acceptance evidence','weighted_mean':totals,'occupied_rooms_over_time':sum(int(v['occupied_rooms']) for v in rows),'cold':sum(int(v['cold']) for v in rows),'hot':sum(int(v['hot']) for v in rows)}
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('dir',type=Path);a.add_argument('--steps',type=int); a=a.parse_args();print(json.dumps(get(a.dir,a.steps),indent=2))
