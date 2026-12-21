"""Exact FeMoCo ANGLE: independent sparse one-body oracle plus affine offset program."""
from __future__ import annotations
import argparse,io,json,re
from pathlib import Path
import numpy as np
import kickmix as km
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas,SELECTION_REGISTER,word_register
from dfthcsos.scoreinfra.circuits import read_circuit_family,register_layout
from dfthcsos.verify import load_inputs,resource_costs
from compact_qrom import bit_table
from compact_lookup_frontier import score_card
from prefix_dfs import anf_coefficients,build_cached_prefix
from rebase_lookup import quotient_rebase,int_words,wrap
from check_words import check
from pair_geometry_price import census,FIRST,FINAL
from affine_dense_bank import sha,SHAPE,BITS

OFFSET=76
BANK_BITS=9

def parts(delta,bits,low=BANK_BITS):
    assert 1<=low<=BANK_BITS
    prefix=delta.copy()
    prefix[OFFSET:]=0
    base=delta[OFFSET::1<<low]
    gen=np.array([base[0]^delta[OFFSET+(1<<j)] for j in range(low)])
    w=np.zeros_like(base[0])[None,:]
    for g in gen:w=np.concatenate((w,w^g[None,:]))
    rows=(base[:,None,:]^w[None,:,:]).reshape(-1,len(base[0]))
    np.testing.assert_array_equal(delta[OFFSET:],rows)
    return prefix,base,gen

def affine_fragment(base,gen,bits):
    b=km.CircuitBuilder()
    a=list(b.create_quantum_register(BANK_BITS+1,SELECTION_REGISTER))
    words=[b.create_quantum_register(bits,word_register(j)) for j in range(base.shape[1])]
    o=[q for word in words for q in word]
    shift=OFFSET
    bor=[None]*(BANK_BITS+1)
    steps=[]
    prior=None
    for i in range(BANK_BITS):
        s=(shift>>i)&1
        if prior is None and not s:continue
        z=b.alloc_qubits(1)[0]
        if prior is None:
            b.x(z); b.cx(a[i],z)
        elif s==0:
            b.x(a[i]); b.init_and(a[i],prior,z); b.x(a[i])
        else:
            b.x(prior); b.init_and(a[i],prior,z); b.x(prior);b.x(z)
        steps.append((i,s,prior,z))
        prior=z
        bor[i+1]=z
    live,tmp,t=b.alloc_qubits(3)
    # Valid addresses a satisfy 0<=a-76<512. On the full 10-bit register,
    # this is exactly that bit 9 of a-76 mod 1024 is zero.
    b.x(live); b.cx(a[-1],live)
    if bor[-1] is not None:b.cx(bor[-1],live)
    vec=bit_table(np.concatenate((base,gen),axis=0),bits)
    ncent=len(base)
    if ncent>1:
        high=BANK_BITS-len(gen)
        assert ncent==1<<high
        nx=list(b.alloc_qubits(high))
        def high_xor():
            for j,z in enumerate(nx,start=len(gen)):
                b.cx(a[j],z)
                if bor[j] is not None:b.cx(bor[j],z)
                if (shift>>j)&1:b.x(z)
        high_xor()
        ff=anf_coefficients(vec[:ncent].copy())
        ws=[live]+list(b.alloc_qubits(ncent-1))
        phase=[]
        for m,mask in enumerate(ff):
            if m:
                lsb=m&-m
                q=nx[lsb.bit_length()-1]
                triple=(ws[m^lsb],q,ws[m]);b.init_and(*triple)
                phase.append(triple)
            for k in np.flatnonzero(mask):b.cx(ws[m],o[int(k)])
        for triple in reversed(phase):b.del_and(*triple)
        high_xor()
    else:
        for k in np.flatnonzero(vec[0]):b.cx(live,o[int(k)])
    for i,mask in enumerate(vec[ncent:]):
        if not np.any(mask):continue
        s=(shift>>i)&1
        b.cx(a[i],tmp)
        if bor[i] is not None:b.cx(bor[i],tmp)
        if s:b.x(tmp)
        b.init_and(live,tmp,t)
        for k in np.flatnonzero(mask):b.cx(t,o[int(k)])
        b.del_and(live,tmp,t)
        if s:b.x(tmp)
        if bor[i] is not None:b.cx(bor[i],tmp)
        b.cx(a[i],tmp)
    if bor[-1] is not None:b.cx(bor[-1],live)
    b.cx(a[-1],live);b.x(live)
    for i,s,x,z in reversed(steps):
        if x is None:
            b.cx(a[i],z);b.x(z)
        elif s==0:
            b.x(a[i]);b.del_and(a[i],x,z);b.x(a[i])
        else:
            b.x(z);b.x(x);b.del_and(a[i],x,z);b.x(x)
    return b.finish_circuit()

def txt(c):
    s=io.StringIO();c.to_file(s,format='kmx')
    return s.getvalue()

def compose(a,b):
    # The leading registers agree byte-for-byte; work is reused only after the
    # prefix oracle is clean. Classical correction outcomes are independent.
    A,B=txt(a),txt(b)
    def split(t):
        lines=t.splitlines()
        k=max(i for i,s in enumerate(lines) if s.startswith('REGISTER '))+1
        return '\n'.join(lines[:k]),'\n'.join(lines[k:])
    ha,aa=split(A);hb,bb=split(B)
    assert ha==hb
    get=re.compile(r'\bb(\d+)\b')
    n=1+max([-1]+[int(i) for i in get.findall(aa)])
    bb=get.sub(lambda m:'b'+str(n+int(m[1])),bb)
    c=km.Circuit(f'{ha}\n{aa}\n{bb}\n')
    assert c.num_qubits==max(a.num_qubits,b.num_qubits)
    assert c.operation_statistics().num_toffoli_like==sum(z.operation_statistics().num_toffoli_like for z in (a,b))
    return c

def price(arc,low):
    tab=arc['actual'];n=len(tab)
    assert n==OFFSET+(1<<BANK_BITS) and int(arc['bits'])==BITS
    only=tab.copy();only[OFFSET:]=0
    options=census(only,BITS,SHAPE,wide=True)
    extra_cache={}
    cards=[]
    for opt in options:
        j=opt['J']
        if j not in extra_cache:
            E=[]
            for d in batch_deltas(tab,j):
                _,base,gen=parts(d,BITS,low)
                f=affine_fragment(base,gen,BITS)
                E.append((f.operation_statistics().num_toffoli_like,f.num_qubits))
            extra_cache[j]=E
        extra=extra_cache[j]
        tp=opt['angle_T_pass']+sum(x[0] for x in extra)
        width=max(opt['angle_width'],max(x[1] for x in extra))
        res=score_card(SHAPE,BITS,j,tp,width,'one-body quotient plus exact affine offset')
        tq=res['total_T']*res['total_Q']
        cards.append(dict(**res,L=opt['L'],K=opt['K'],one_body_T_pass=opt['angle_T_pass'],
                          affine_T_pass=sum(x[0] for x in extra),recipe_bodies=opt['batches_T'],
                          onebody_peak=opt['angle_width'],affine_fragments=extra,cost_TQ=tq,active_affine_low_bits=low,
                          lambda_cap_round=FIRST/tq,lambda_cap_final=FINAL/tq))
    return sorted(cards,key=lambda x:x['cost_TQ'])

def exact(arc,design,out):
    words=arc['actual']
    low=design['active_affine_low_bits']
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'submission.npz',angle_words=words)
    receipts=[]
    for k,d in enumerate(batch_deltas(words,design['J'])):
        pref,base,gen=parts(d,BITS,low)
        data,op,_=quotient_rebase(bit_table(pref,BITS),design['L'])
        c0=wrap(build_cached_prefix(int_words(data,BITS),BITS,design['L'],design['K'],compress_output=True),op)
        c1=affine_fragment(base,gen,BITS)
        assert c0.operation_statistics().num_toffoli_like==design['recipe_bodies'][k]
        assert c1.operation_statistics().num_toffoli_like==design['affine_fragments'][k][0]
        c=compose(c0,c1)
        file=out/f'angle_k_{k}.kmb'
        c.to_file(file,format='kmb')
        receipts.append(dict(T=c.operation_statistics().num_toffoli_like,Q=c.num_qubits,sha256=sha(file)))
    assert sum(x['T'] for x in receipts)==design['angle_T_pass']
    assert max(x['Q'] for x in receipts)==design['angle_width']
    circuits=read_circuit_family(out)
    lay=register_layout(circuits)
    inp=load_inputs(dict(U=arc['u'],W=arc['w'],H2_I=arc['w'].sum(axis=1),
                         H1_I=arc['H1_I'],Hsym_lower=arc['Hsym_lower']))
    tot=resource_costs(inp,circuits,BITS,2*design['angle_T_pass'])
    assert tot['qubits']==design['total_Q']
    assert tot['toffoli']==design['total_T'] and tot['angles_within_cap']
    check(out,seed=52144)
    return dict(angle_word_lookup='PASS',cases=len(circuits)*8*(1<<len(lay.selection)),
                official_resource_api=tot,batches=receipts)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--no-emit',action='store_true')
    p.add_argument('--low',type=int,default=BANK_BITS)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    arc=dict(np.load(a.archive,allow_pickle=False))
    choices=price(arc,a.low)
    best=choices[0]
    print('affine dedicated price',best,flush=True)
    info=dict(scope=__doc__,archive_sha256=sha(a.archive),shape=SHAPE,bits=BITS,
              no_chemistry_claim=True,exact_layouts=len(choices),best=best,runnersup=choices[1:5])
    if not a.no_emit:info['emitted']=exact(arc,best,a.out/'lookup')
    (a.out/'receipt.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
