from audit import *
def robust(rc):
 D=rc['rounded_normals_scale'];ax=[[0,0] for i in range(rc['n'])];den=0;ws=0
 for w,i,j,x,y,f in rc['rows']:
  if j>=0:ws+=w;ax[i][0]-=w*x;ax[i][1]-=w*y;ax[j][0]+=w*x;ax[j][1]+=w*y
  else:ax[i][0]+=f*w*x;ax[i][1]+=f*w*y;den+=w*D*int(f>0)
 den-=sum(min(v,0) for z in ax for v in z)
 # If each original floating direction component differs by <=1/D,
 # the unscaled center projections may change by <=2L/D; the two
 # square projections together by <=2/D. At any challenger L<=20,
 # weakening each integer-direction pair row by 42 suffices.
 return checkcert(rc)-F(42*ws,den)
def main(src,out):
 z=json.loads((out/'selection.json').read_text());m=build(read(src,[332])[332],.32);S0={tuple(a['edge']) for a in z['selected']};rc=optimize(m,S0);T=F('18.739305512003614')
 sets=[json.loads(gzip.decompress((out/file).read_bytes())) for file in ('trees.json.gz','branch_proofs_0.json.gz','branch_proofs_1.json.gz')]
 a=[[robust(r) for r in rs] for rs in sets];assert all(min(v)>T for v in a)
 ans=dict(drop_only_shared_LP_numeric_side=rc['float_relax_L'],drop_only_dual_exact_lower=rc['exact_lower'],finite_precision_normal_recertified_min_side_per_bank=[float(min(v)) for v in a],max_difference_per_normal_component=1/D,applies_to_challenger_side_at_most=20,all_113_and_10_still_closed=True)
 (out/'margins.json').write_text(json.dumps(ans,indent=2));print(ans)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
