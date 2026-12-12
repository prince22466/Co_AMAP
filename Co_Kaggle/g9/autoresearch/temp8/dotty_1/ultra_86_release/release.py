"""One physical relative-motion release from n86's owned near-contact graph."""
import argparse,collections,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from ..ultra_86_stress.stress import nominal,baseface,system,sha,AT,N,TARGET

DEG=1.25;TH=math.radians(DEG);RHO=.03;NEAR=3.e-6
OLD=Path('dotty_1/ultra_86_stress/stress.json')
def pair(c):return c['i'],c['j']

def shortpaths(G,i,j,exclude=()):
    Q=collections.deque([i]);seen={i:None}
    while Q:
        a=Q.popleft()
        if a==j:
            p=[a]
            while p[-1]!=i:p.append(seen[p[-1]])
            return p[::-1]
        for b in sorted(G[a]):
            if b in seen or tuple(sorted((a,b))) in exclude:continue
            seen[b]=a;Q.append(b)
    return []

class Model:
    def __init__(self):
        Q,P,g,A=nominal()
        self.P,self.g=P,g
        self.faces={pair(c):c for c in baseface(P,g,NEAR)}
        self.G=collections.defaultdict(set)
        for i,j in self.faces:self.G[i].add(j);self.G[j].add(i)
        self.cert=json.loads(OLD.read_bytes())
        self.S=sorted({tuple(row[1:3]) for row,w in self.cert['cases']['forced_individual_1p25deg']['stress'] if row[0]!='wall'})
        assert all(e in self.faces for e in self.S)
        self.base=self.matrix(self.faces.values(),RHO)
        self.wall=[v for v in self.base if v[0][0]=='wall']
        self.common={ij:self.matrix([f],RHO)[4*N:] for ij,f in self.faces.items()}

    def matrix(self,faces,rho):
        A,h,M=system(self.P,self.g,faces,'independent',TH,rho,rho)
        return list(zip(M,A,h))

    def row_case(self,ij,o,q,sg,rho):
        i,j=ij;w=i+j-o
        d=self.P[j,:2]-self.P[i,:2];psi=self.P[o,2]+q*math.pi/2
        n=sg*np.array([math.cos(psi),math.sin(psi)]);t=np.array([-n[1],n[0]])
        dl=self.P[w,2]-psi
        h=.5*(1+abs(math.cos(dl))+abs(math.sin(dl)))
        old=dict(i=i,j=j,owner=o,other=w,q=q,sgn=sg,normal=n,tangent=t,delta=dl,score=float(n@d-h),b=float(t@d),h=h,alt=[])
        E=self.matrix([old],rho)[4*N:]
        return E

    def solve(self,frees,split=None,tubes=0,tangent=None):
        bypair={tuple(t[:2]):t[2:] for t in (([split] if split and isinstance(split[0],int) else split) or [])}
        rows=list(self.wall);paths=[];dropped=[]
        for ij,f in self.faces.items():
            if ij not in frees:rows.extend(self.common[ij]);continue
            p=shortpaths(self.G,*ij,frees);rad=round(RHO*(len(p)-1),14) if p else 100.
            paths.append((ij,p,rad))
            if ij in bypair:
                custom=self.row_case(ij,*bypair[ij],(tangent or {}).get(ij,rad))
            elif rad>=.36:custom=[]
            else:custom=self.matrix([f],rad)[4*N:]
            if not custom:dropped.append(ij)
            rows.extend(custom)
        if tubes:
            W=len(rows[0][1]);lims={tuple(ij):r for ij,p,r in paths}
            for (i,j),f in self.faces.items():
                r=lims.get((i,j),RHO)
                d=self.P[j,:2]-self.P[i,:2]
                for k,sg in itertools.product(range(tubes//2),(-1,1)):
                    a=k*2*math.pi/tubes;n=np.array([math.cos(a),math.sin(a)])*sg
                    z=np.zeros(W);z[2*i:2*i+2]=-n;z[2*j:2*j+2]=n
                    rows.append((['tube',i,j,k,sg,tubes],z,float(n@d-r)))
        meta,R,H=zip(*rows);R=np.array(R);H=np.array(H)
        k=2*N;cnt=R.shape[1];c=np.zeros(cnt);c[k]=1
        B=np.c_[R.T,*[np.eye(cnt)[:,j]*d for j in range(k+1,cnt) for d in (-1,1)]]
        q=np.r_[H,np.full(2*(cnt-k-1),-TH)]
        z=linprog(-q,A_eq=B,b_eq=c,bounds=(0,None),method='highs',
                  options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        assert z.success,z.message
        sw=np.maximum(z.x[:len(H)],0);r=c-R.T@sw
        lb=float((sw@H-TH*np.abs(r[k+1:]).sum())/(1+np.abs(r[:k+1]).sum())-2.e-8)
        return dict(protected=lb>TARGET,bound=lb,paths=paths,dropped=dropped,
                    stress=[(meta[i],float(sw[i])) for i in np.flatnonzero(sw>0)],
                    stress_labels=sorted(set(x for row,w in [(meta[i],sw[i]) for i in np.flatnonzero(sw>0)]
                                             for x in (row[1:3] if row[0]!='wall' else row[1:2]))))

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    M=Model()
    Z=[]
    for ij in M.S:
        q=M.solve({ij});print(ij,q['paths'][0][2],q['bound'],q['dropped'],flush=True)
        Z.append(q)
    B=[]
    for case,k in [([72,75,75,0,1],0),([72,75,72,1,-1],16)]:
        q=M.solve({(72,75)},case,k);q['split']=case;q['tube_directions']=k
        print('split',case,q['bound'],q['dropped'],flush=True)
        B.append(q)
    e=(72,75);two=[]
    at=lambda q:{tuple(row[1:3]) for row,w in q['stress'] if row[0]!='wall'}
    support=[at(q) for q in B]
    for f in M.faces:
        if f==e:continue
        X={e,f}
        paths=[]
        for t in sorted(X):
            p=shortpaths(M.G,*t,X);r=round(RHO*(len(p)-1),14) if p else 100.
            paths.append((t,p,r))
        r=next(r for t,p,r in paths if t==e)
        cases=[]
        for k,b in enumerate(B):
            if r<=.06 and f not in support[k] and b['protected']:
                cases.append({'reuse':k,'bound':b['bound'],'protected':True})
            elif r<=.12:
                x=M.solve(X,b['split'],b['tube_directions'])
                assert sorted(x.pop('paths'))==sorted(paths)
                cases.append(x)
            else:
                cases.append({'unresolved_without_solve':True,'protected':False})
        two.append(dict(paths=paths,second=f,cases=cases))
    S=[p['second'] for p in two if not all(q['protected'] for q in p['cases'])]
    print('two: ',len(two)-len(S),'closed; unresolved:',S,flush=True)
    targeted=[]
    X={(72,74),(72,75)}
    for side in ([72,74,74,1,-1],[72,74,72,1,-1]):
        S2=[[72,75,75,0,1],side]
        q=M.solve(X,S2,16);q['split']=S2
        print('targeted',S2,q['bound'],q['dropped'],flush=True)
        targeted.append(q)
    dominant=[[72,75,75,0,1],[72,74,74,1,-1]]
    tangential=M.solve(X,dominant,16,{(72,74):.109})
    tangential['split']=dominant
    tangential['tangent']=[[72,74,.109]]
    print('tangential cutoff',tangential['bound'],flush=True)
    out=dict(near_gap=NEAR,theta_deg=DEG,relative_rad=RHO,gate=TARGET,
             nominal_degrees=AT,graph=list(M.faces),old_sha=sha(OLD),one=Z,sign_branches=B,
             central_two=two,
             central_two_unresolved=S,targeted_two=targeted,tangential=tangential)
    (d/'release.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
