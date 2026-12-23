"""Keep high angle bits exact; fit just the low planes on shared seven-bit codebooks."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from codebook import compute_target, fit_codes, screen, sensitivity


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--verifier',required=True,type=Path)
    a.add_argument('--candidate',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--planes',nargs='+',type=int,default=[1,2,3])
    a.add_argument('--save-local',type=Path)
    opt=a.parse_args()
    sys.path[:0]=[str(opt.verifier.resolve().parent),str((opt.candidate/'research/round01').resolve())]
    from dfthcsos.verify import load_inputs
    from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
    from compile_xor import build
    m=load_inputs(opt.candidate/'submission.npz')
    with np.load(opt.candidate/'submission.npz',allow_pickle=False) as archive:
        T=archive['angle_words'].astype(np.uint8)
        edges=archive['tree_edges']
    t,p,q,metric=compute_target(m)
    W=sensitivity(T,edges,m.w)
    result=[]
    for planes in opt.planes:
        if not 1<=planes<=7:raise ValueError("invalid number of planes")
        ncode=1<<planes
        lowmask=ncode-1
        H,L,low,tr=fit_codes(T&lowmask,W,4,0,10,66981,'coherent',ncode)
        fitted=(T & (127-lowmask)) | low
        if np.max(abs(fitted.astype(int)-T))>lowmask:raise RuntimeError("high bits changed")
        circuits=[build(d,brot=7,low=4) for d in batch_deltas(fitted,5)]
        count=[int(c.operation_statistics().num_toffoli_like) for c in circuits]
        width=[int(c.num_qubits) for c in circuits]
        if max(width)>128:raise ValueError("width overflow")
        row={'planes':planes,'low_address_bits':4,'shared_overlap_bits':0,
             'scope':'low planes H[high] XOR L[low], higher planes exact; true emitted resources, no score',
             'changed_raw_angles':int(np.sum(fitted!=T)),
             'max_word_distance':int(np.max(abs(fitted.astype(int)-T))),
             'trained_native_low_bit_entries':int(H.size+L.size),
             'surrogate_history':tr,'counts':count,'width':width,
             'lookup_toffoli_per_pass':sum(count),**screen(fitted,m,edges,t,p,q,metric)}
        result.append(row)
        print(row,flush=True)
        if opt.save_local is not None:
            dst=opt.save_local/f'planes-{planes}'
            if dst.exists() and any(dst.iterdir()):raise ValueError("nonempty directory")
            dst.mkdir(parents=True,exist_ok=True)
            np.savez(dst/'submission.npz',angle_words=fitted.astype(int),tree_edges=edges)
            for k,c in enumerate(circuits):c.to_file(dst/f'angle_k_{k}.kmb',format='kmb')
        opt.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
