"""One-sided preflight. Run gate.py first; no PASS or ranking by fit."""
from .gate import *
import argparse
def screen(moves,small=False,keep207=False,keep2=False):
    """moves={role:max Euclidean travel} (decimal strings), free angles.
    Nonexceptions MUST obey the chart in README; extra disks opt-in.
    """
    if set(moves)-set(roles):raise ValueError('only the 143 registered roles belong in moves')
    if keep2 and not keep207:raise ValueError('keep2 is used only with keep207')
    limits={i:F(str(t))for i,t in moves.items()}
    if any(t<0 for t in limits.values()):raise ValueError('negative travel')
    missing=[k for k,q in enumerate(cases,1)if q.isdisjoint(moves)]
    if missing:return dict(excluded=True,reason='intact large-chart certificate',indices=missing)
    if small:
        blades=[blade(i,t,b,pt('.0061'),pt('15.799571'))[0]for i,t,b in BLADES]
        missing=[i for (i,t,b),q in zip(BLADES,blades)if q.isdisjoint(moves)]
        if missing:return dict(excluded=True,reason='intact blade',starts=missing)
        if len(moves)==4:
            for j in [132,150,168,186]:
                if j in limits and limits[j]<=F('.70'):
                    return dict(excluded=True,reason='upright still carries the blade',
                                role=j,must_exceed='.70')
    if len(moves)==3:
        i=key(moves)
        bound={203:('.80'if keep2 else '.60'if keep207 else '.285'),
               205:'.80',226:'1.01'}[i]
        if limits[i]<=F(bound):
            return dict(excluded=True,reason='corner cannot release',role=i,must_exceed=bound)
    return dict(excluded=False,reason='unresolved; not a legal packing test')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--small',action='store_true',help='require both nominal charts')
    p.add_argument('--keep207',action='store_true',help='bound #207 drift by .032')
    p.add_argument('--keep2',action='store_true',help='also bound #2 drift by .032')
    p.add_argument('moves',nargs='*',help='ROLE:MAX_TRAVEL for each changed registered role')
    a=p.parse_args()
    args={int(s.split(':')[0]):s.split(':')[1]for s in a.moves}
    if len(args)!=len(a.moves):p.error('duplicate role')
    print(json.dumps(screen(args,a.small,a.keep207,a.keep2)))

