"""Count feasible exact FeMoCo layouts for compact fixed molecular charts, then optionally emit."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import read_circuit_family,register_layout
from dfthcsos.verify import load_inputs,resource_costs,heuristic_costs
from compact_qrom import bit_table
from compact_lookup_frontier import dfs_dims,mixed_count,score_card
from prefix_dfs import anf_coefficients,output_basis,build_cached_prefix
from rebase_lookup import quotient_rebase,int_words,wrap
from check_words import check

FIRST=3355599588.3155375/(1.851791184745198+3.)
FINAL=3355599588.3155375/30

def census(table,bits,shape,wide=False):
    n=(len(table)-1).bit_length()
    if bits<6:js=(5,8,11,14)
    else:js=(4,6,8)
    if wide:js=range(3,17) if bits<6 else range(3,10)
    seen=[]
    for j in js:
        configs={}
        for L in (4,5,6):
            for K in range(0,n-L):
                if not wide and K>3:continue
                q,t=dfs_dims(n,j*bits,L,K)
                if q<=128:configs[(L,K)]=[t,q,0,[]]
        for delta in batch_deltas(table,j):
            raw=bit_table(delta,bits)
            cache={}
            for (L,K),x in configs.items():
                if L not in cache:
                    tb,_,_=quotient_rebase(raw,L)
                    cache[L]=anf_coefficients(output_basis(tb)[0])
                inc=mixed_count(cache[L],L,K)+x[0]
                x[2]+=inc
                x[3].append(inc)
        for (L,K),(tt,q,T,rows) in configs.items():
            card=score_card(shape,bits,j,T,q,'quotient DFS')
            tq=card['total_T']*card['total_Q']
            seen.append(dict(L=L,K=K,**card,batches_T=rows,lambda_cap_round=FIRST/tq,
                             lambda_cap_final=FINAL/tq,cost_TQ=tq))
    seen.sort(key=lambda x:x['cost_TQ'])
    return seen

def emit(d,recipe,out):
    words=d['actual'];bits=int(d['bits'])
    L,K,J=(recipe[k] for k in ('L','K','J'))
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'submission.npz',angle_words=words)
    parts=[]
    for i,delta in enumerate(batch_deltas(words,J)):
        raw=bit_table(delta,bits)
        tr,ops,_=quotient_rebase(raw,L)
        c=wrap(build_cached_prefix(int_words(tr,bits),bits,L,K,compress_output=True),ops)
        t,q=c.operation_statistics().num_toffoli_like,c.num_qubits
        assert t==recipe['batches_T'][i] and q==recipe['angle_width']
        file=out/f'angle_k_{i}.kmb'
        c.to_file(file,format='kmb')
        parts.append(dict(T=t,Q=q,SHA256=hashlib.sha256(file.read_bytes()).hexdigest()))
    circuits=read_circuit_family(out)
    inputs=load_inputs(dict(U=d['u'],W=d['w'],H2_I=d['w'].sum(axis=1),H1_I=d['H1_I'],Hsym_lower=d['Hsym_lower']))
    stat=resource_costs(inputs,circuits,bits,2*recipe['angle_T_pass'])
    assert stat['toffoli']==recipe['total_T'] and stat['qubits']==recipe['total_Q'] and stat['angles_within_cap']
    check(out,seed=52144)
    layout=register_layout(circuits)
    return dict(angle_word_lookup='PASS',cases=len(circuits)*8*(1<<len(layout.selection)),batches=parts,official_resource_api=stat)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('numeric',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--wide',action='store_true')
    p.add_argument('--emit',nargs='*',default=[],help='Exact archive basenames to compile and exhaustively check.')
    p.add_argument('--include',nargs='*',default=[])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    rec=json.loads((a.numeric/'receipt.json').read_text())
    out=dict(s14_sha256=rec['s14_sha256'],round_ceiling=FIRST,final_ceiling=FINAL,
             disclaimer='Exact emitted/static resources, candidate chemistry is tested separately; not submission scores.',
             cards=[])
    for item in rec['results']:
        f=a.numeric/item['artifact_name']
        if a.include and f.stem not in a.include:continue
        pin=hashlib.sha256(f.read_bytes()).hexdigest()
        assert pin==item['artifact_sha256']
        d=dict(np.load(f,allow_pickle=False)); shape=d['w'].shape
        cases=census(d['actual'],int(d['bits']),shape,a.wide)
        assert cases
        rs=cases[0]
        lam=item['metrics']['lambda_eff']
        rd=dict(name=f.name,archive_sha256=pin,shape=shape,best=rs,
                num_layouts_considered=len(cases),nearest_layouts=cases[:4],
                measured_lambda_eff=lam,scaled_resource_at_measured_lambda=None if lam is None else lam*rs['cost_TQ'],
                E1_Ha=item['metrics']['error_1'],E2_Ha=item['metrics']['error_2'])
        floor=heuristic_costs(76,*shape,int(d['bits']))
        rd['angle_free_fixed_T']=floor['toffoli']
        rd['no_angle_resources_lower_bound_at_measured_lambda']=None if lam is None else lam*floor['toffoli']*(floor['persistent_qubits']+floor['temporary_qubits']+int(d['bits']))
        if f.stem in a.emit:rd['emitted']=emit(d,rs,a.out/f.stem)
        out['cards'].append(rd)
        (a.out/'receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
        print(f.name,'E2',rd['E2_Ha'],'card',rs['angle_T_pass'],rs['angle_width'],rs['total_Q'],rs['lambda_cap_round'],rs['lambda_cap_final'],rd.get('emitted',{}).get('cases'),flush=True)

if __name__=='__main__':main()
