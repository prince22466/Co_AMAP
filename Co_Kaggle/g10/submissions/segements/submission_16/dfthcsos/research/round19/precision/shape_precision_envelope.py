"""Finite FeMoCo resource envelope by shape and precision; no chemistry claim."""
import argparse, json, math
from pathlib import Path
from compact_lookup_frontier import dfs_dims,score_card
from envelope import prep,TARGET,LAM_FLOOR

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);a=p.parse_args()
    result={}
    for bits in (6,7,8,9):
        rows=[]; b8=[]
        for r in range(10,55):
            for b in range(17,49):
                if not 500<=r*b<=800:continue
                for c in range(math.ceil(290/r),b+1):
                    st=prep(r,b,c,bits)
                    lower_q=st[1]+st[2]
                    j=8;n=(76+r*b-1).bit_length()
                    choices=[dfs_dims(n,j*bits,l,k)[0] for l in (4,5,6)
                             for k in (0,1,2) if n>=l+k]
                    qangle=min(choices)
                    rows.append(dict(R=r,B=b,C=c,rank_cap=r*c,angle_free=lambda_val(st[0],lower_q,LAM_FLOOR)))
                    if qangle<=128:
                        total_q=st[1]+j*bits+max(st[2],qangle-n-j*bits)
                        cap=math.floor(.5*(TARGET/(52.*total_q)-st[0]))
                        b8.append(dict(R=r,B=b,C=c,rank_cap=r*c,qangle=qangle,total_Q=total_q,
                                       cap_T_per_pass_at_52=cap,proxy_at_1100=lambda_val(st[0]+2200,total_q,52.)))
        result[str(bits)]=dict(scanned=len(rows),optimistic_free_lookup_failing_at_floor=sum(x['angle_free']>TARGET for x in rows),
            best_free_lookup=min(rows,key=lambda x:x['angle_free']),best_J8_scenario=sorted(b8,key=lambda x:-x['cap_T_per_pass_at_52'])[:12],
            J8_at_least_1100_T_at_lambda52=sum(x['cap_T_per_pass_at_52']>=1100 for x in b8))
        for x in sorted(b8,key=lambda x:-x['cap_T_per_pass_at_52'])[:2]:
            card=score_card((x['R'],x['B'],x['C']),bits,8,1100,x['qangle'],'envelope scenario')
            assert card['cap_at_lambda52']==x['cap_T_per_pass_at_52'] and card['proxy_lambda52']==x['proxy_at_1100']
    a.out.write_text(json.dumps(result,indent=2)+'\n')

def lambda_val(t,q,a):return t*q*a
if __name__=='__main__':main()
