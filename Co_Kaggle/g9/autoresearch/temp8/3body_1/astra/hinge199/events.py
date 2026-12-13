"""First arc requirement: stationary-support walls. No non-core position is fitted."""
from graph import *
from mpmath import mp
mp.dps=75

def corners(rows,i):
    a=rows[i]
    x,y,t=[mp.mpf(a[k]) for k in ('x','y','angle')]
    c=mp.cos(t)/2;s=mp.sin(t)/2
    return [(x+u*c-v*s,y+u*s+v*c) for u in (-1,1) for v in (-1,1)]

def extent(rows,S):
    pts=[(x,i,n) for i in S for n,x in enumerate(corners(rows,i))]
    axes=[]
    for k in (0,1):
        lo=min(pts,key=lambda x:x[0][k]);hi=max(pts,key=lambda x:x[0][k])
        axes.append(dict(tiles=[lo[1],hi[1]],vertices=[lo[2],hi[2]],lo=str(lo[0][k]),hi=str(hi[0][k]),
                         span=str(hi[0][k]-lo[0][k])))
    return dict(extrema=axes,width=str(max(mp.mpf(q['span']) for q in axes)))

def admission(src,o):
    b=(o/'graph.json').read_bytes();g=json.loads(b)
    raw=src.read_bytes();assert sha(raw)==g['source_sha']
    rows=sorted(csv.DictReader(io.StringIO(raw.decode())),key=lambda r:int(r['square_id']))
    threshold=mp.mpf('14.61458985')
    zero=extent(rows,g['core'])
    audit=dict(graph_sha=sha(b),locked_zero=zero,tested_degrees=[-5,5],
               eligible_bridges=len(g['preordered']),threshold=str(threshold),tests=[])
    for r in g['preordered']:
        fixed=sorted(set(g['core'])-set(r['moving']))
        fixed_extent=extent(rows,fixed)
        # A stronger-than-needed certificate with exact decimal input arithmetic.
        # Project the inscribed unit-diameter disk of each stationary tile.
        left,right=fixed_extent['extrema'][0]['tiles']
        xspan=DD(rows[right]['x'])-DD(rows[left]['x'])+DD(1)
        excess=xspan-DD('14.61458985')
        gap=mp.mpf(fixed_extent['width'])-threshold
        z=dict(pair=r['pair'],moving=r['moving'],stationary=fixed,fixed=fixed_extent,
               stationary_excess=str(gap),exact_x_bound=str(xspan),exact_excess=str(excess),
               all_angles_fail_walls=bool(excess>0))
        audit['tests'].append(z)
        print('bridge',r['pair'],'zero',zero['width'],'stationary',fixed_extent,
              'wall obstruction',z['all_angles_fail_walls'])
    audit.update(stationary_blocks_all=all(r['all_angles_fail_walls'] for r in audit['tests']),
                 cpu=time.process_time())
    (o/'events.json').write_text(json.dumps(audit,indent=2)+'\n')
if __name__=='__main__':admission(Path(sys.argv[1]),Path(sys.argv[2]))
