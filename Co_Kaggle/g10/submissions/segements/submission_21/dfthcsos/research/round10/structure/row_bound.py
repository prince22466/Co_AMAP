"""Numerical certificate for arbitrary balanced deletion of ORIGINAL seven-bit rows (not re-trained angles)."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular, eigvalsh
from dfthcsos.verify import load_inputs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from row_screen import span,get_target

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    m=load_inputs(args.input); target,p,q,scale=get_target(m)
    with np.load(args.input,allow_pickle=False) as g:
        u=reconstruct_u_vectors(g['angle_words']/64.,g['tree_edges'])[76:]
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    F=u[:,p]*u[:,q]*scale
    Q,R,M,err=span(F,target)
    inv=solve_triangular(R,np.eye(len(R)),check_finite=False)
    D=inv/np.linalg.norm(inv,axis=1)[:,None]
    Y=D@M
    single_projected_energy=np.einsum('ij,ij->i',Y,Y)
    single=(2*single_projected_energy-np.einsum('ij,ij->i',Y,D)**2)
    R,B=9,127
    # Lower bound for ANY set deleting B-b distinct original rows per group.
    ordered=np.sort(single.reshape(R,B),axis=1)
    ordered_energy=np.sort(single_projected_energy.reshape(R,B),axis=1)
    gram=D@D.T
    rho=float(eigvalsh(gram,subset_by_index=[len(gram)-1,len(gram)-1],check_finite=False)[0])
    # Scale the dual frame: if D^T diag(a)D <= rho_a I then the projector
    # onto any deleted span dominates the analogous partial sum / rho_a.
    # Choose the strongest of a finite list of valid per-family certificates.
    weights=[('equal',np.ones(len(D)))]
    for power in (0.25,0.5,0.75,1,1.5,2):
        weights.append(('energy_'+str(power),(single_projected_energy/np.median(single_projected_energy))**(-power)))
        weights.append(('frame_'+str(power),np.sum(gram**2,axis=1)**(-power)))
    weights += [('primal_diag',np.sum(inv**2,axis=1)),('inverse_primal_diag',1/np.sum(inv**2,axis=1))]
    arows={}
    for name,wgt in weights:
        wt=np.sqrt(wgt)
        rg=float(eigvalsh((gram*wt)*wt[:,None],subset_by_index=[len(gram)-1,len(gram)-1],check_finite=False)[0])
        arows[name]=np.sort((single_projected_energy*wgt/rg).reshape(9,127),axis=1)
    rows=[]
    for b in [126,125,124,120,112,111,105,95,79,63]:
        n=B-b
        lb_max=float(np.sqrt(err**2+ordered[:,n-1].max()))
        lb_sum=float(np.sqrt(err**2+np.sum(ordered_energy[:,:n])/rho))
        certified={k:float(np.sqrt(err**2+np.sum(x[:,:n]))) for k,x in arows.items()}
        # Clip each group's contribution at its guaranteed order statistic:
        # leaves sorted-smallest sum unchanged and can reduce spectral norm.
        if b in [111,95,94,79,63]:
            for name,wgt in weights[:7]:
                eng=(wgt*single_projected_energy).reshape(9,127)
                quant=np.partition(eng,n-1,axis=1)[:,n-1]
                aw=(np.minimum(eng,quant[:,None]).ravel()/single_projected_energy)
                sw=np.sqrt(aw)
                lam=float(eigvalsh((gram*sw)*sw[:,None],subset_by_index=[len(gram)-1,len(gram)-1],check_finite=False)[0])
                cert=float(np.sqrt(err**2+np.sum(np.sort((single_projected_energy*aw/lam).reshape(9,127),axis=1)[:,:n])))
                certified[name+'_clipped']=cert
        best=max(certified,key=certified.get)
        rows.append(dict(B=b,weighted_trace_Ha=certified[best],best_scaling=best,any_subset_min_error_by_worst_endpoint_Ha=lb_max,any_subset_min_error_by_frame_trace_Ha=lb_sum))
    # Recompute after selected single deletions, independent QR decomposition; includes large and small effects.
    ids=[int(np.argmin(single)),int(np.argmax(single)),76,526]
    residual=[]
    for i in ids:
        predicted=np.sqrt(err**2+single[i])
        measured=span(np.delete(F,i,axis=0),target)[-1]
        if abs(predicted-measured)>1e-8: raise ArithmeticError((predicted,measured))
        residual.append(abs(predicted-measured))
    receipt=dict(scope='All subsets retaining exactly b of 127 published seven-bit rows per original group, no new angle vectors; unrestricted covariance, measured numerically.',full_basis_floor_ha=err,eligible_for_single_deletion_at_20mHa=((single+err**2<=.02**2).reshape(R,B).sum(1)).tolist(),normalized_duals_gram_max_eigenvalue=rho,max_abs_direct_QR_spotcheck_ha=max(residual),bounds=rows)
    args.out.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__': main()
