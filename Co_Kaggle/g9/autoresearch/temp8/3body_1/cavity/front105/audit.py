"""Independent fixed-grid all-origin certificate using a common inscribed proxy, not generator pruning."""
from geom import *
from collections import Counter
import sys
NG=2**24;FQ=10**7;J=8
def rnd(z,q):
    if isinstance(z,F):v=round(z*q)
    else:v=round(float(z.mid)*q)
    need(abs(z*q-v)<1,'bad quantization');return int(v)
def lo(z):
    v=math.floor(float(z.a)*FQ)-1;need(I(v)<=z*FQ,'bound');return v
def candidates(arm):
    # Independent formula: k_j=j+1+d simplifies post-conversion y to i+j/2+d/12+131/156.
    pos={};labels=[];r=F(100000001,100000000)
    def ix(p):
        if p not in pos:pos[p]=len(pos)
        return pos[p]
    for j in range(-32,33):
        for d in (range(3) if arm=='mixed'else[0]):
            for i in range(-32,33):
                if arm=='inclined'or(arm=='mixed' and i-j<=d):
                    x=F(17+24*j+2*i,26);y=F(17+10*j+29*i,26);z=1;h=F(17,26)
                else:
                    x=F(2*j+1,2);y=F(2*i+1,2)if arm=='upright'else F(i)+F(j,2)+F(d,12)+F(131,156);z=0;h=F(1,2)
                x*=r;y*=r
                if x+F(1,2)>=h and x-F(1,2)<=W-h and y+8>=h and y-8<=W-h:labels.append((j,d,i,ix((x,y,z))))
    return list(pos),labels
def verify(arm,rr):
    pts,terms=candidates(arm);receipt=json.loads((ROOT/(arm+'.json')).read_text());need(len(pts)==receipt['rational_unique_sites'],'site count')
    P=[(F(q['x'])+W/2,W/2-F(q['y']))for q in rr[45:]];ax=[((iv.cos(I(q['angle'])),-iv.sin(I(q['angle']))),(iv.sin(I(q['angle'])),iv.cos(I(q['angle']))))for q in rr[45:]]
    p=np.array([[rnd(x,NG),rnd(y,NG)]for x,y,t in pts],dtype=np.int64);stock=np.array([[rnd(x,NG),rnd(y,NG)]for x,y in P],dtype=np.int64)
    dx=p[:,None,0]-stock[None,:,0];dy=p[:,None,1]-stock[None,:,1];si,oi=np.where((abs(dx)<2*NG+10)&(abs(dy)<10*NG+10))
    its=[((I(1),I(0)),(I(0),I(1))),((I(12)/13,I(5)/13),(-I(5)/13,I(12)/13))];zz=np.array([z for x,y,z in pts],dtype=np.int64);tids=zz[si]
    # Each uniform translation-cell's half side is 1/16; beta-oriented common proxy fits every possible shifted square.
    r=F(1,2*J);H=[ivf(F(1,2)-r),ivf(F(1,2)-r*F(17,13))];tab=[];wlo=[]
    for z,aa in enumerate(its):
        wlo.append(lo(H[z]*(abs(aa[0][0])+abs(aa[0][1]))));one=[]
        for old in ax:
            fields=[]
            for a,b in list(aa)+list(old):
                rad=H[z]*sum(abs(a*u+b*v)for u,v in aa)+sum(abs(a*u+b*v)for u,v in old)/2
                fields.append([rnd(a,FQ),rnd(b,FQ),lo(rad)*NG])
            one.append(fields)
        tab.append(one)
    vt=np.array(tab,dtype=np.int64)[tids,oi];nx=vt[:,:,0];ny=vt[:,:,1];th=vt[:,:,2];base=dx[si,oi,None]*nx+dy[si,oi,None]*ny
    need(np.max(np.abs(p))<20*NG and np.max(np.abs(stock))<11*NG and 100*NG*FQ<2**62,'error budget')
    # |center difference|_1 <64, sum of both center quantization errors <2/NG per coordinate.
    guard=64*NG+8*FQ;ww=np.array(wlo,dtype=np.int64)[zz]*NG;Wq=int(W*FQ)
    cols=np.array([(j+32)*3+d for j,d,i,l in terms]);ids=np.array([l for j,d,i,l in terms]);hist=Counter()
    for ix in range(J):
        tx=(-J+2*ix+1)*NG//(2*J)
        for iy in range(16*J):
            ty=(-16*J+2*iy+1)*NG//(2*J)
            blocked=(abs(base+tx*nx+ty*ny)+guard<th).all(axis=1)
            mincenter=(np.minimum(p[:,0]+tx,p[:,1]+ty)-2)*FQ;maxcenter=(np.maximum(p[:,0]+tx,p[:,1]+ty)+2)*FQ
            # Conservative outer use lower/upper center by +/-2 quant units; wall fails ONLY when every pose fails.
            ok=(mincenter+4*FQ>=ww)&(maxcenter-4*FQ+ww<=Wq*NG)
            ok&=(np.bincount(si[blocked],minlength=len(pts))==0)
            counts=np.bincount(cols[ok[ids]],minlength=65*3).reshape((65,3))
            if arm=='mixed':
                # Reverse recurrence: for current d, next e>=d-1; ignore optional tiles never improves count.
                tail=[0,0,0]
                for a,b,c0 in counts[::-1]:
                    prev=tail;tail=[int(a)+max(prev),int(b)+max(prev),int(c0)+max(prev[1:])]
                upper=max(tail)
            else:upper=int(counts[:,0].sum())
            hist[upper]+=1
    need(max(hist)<=45,'guarded uniform cover inconclusive, do not claim independent closure')
    # Verify all constituent literal exported poses match declared index selection/registry and static positions.
    w=receipt['strongest_witness'];regx=F(w['tx_tick'],receipt['candidate_origin_scale']);regy=F(w['ty_tick'],receipt['candidate_origin_scale']);cs=w['ids'];word=w['front_delays'] if arm=='mixed' else [0]*65
    need(len(word)==65 and all(word[i+1]+1>=word[i] for i in range(64))and all(d in [0,1,2]for d in word),'front')
    # The independent site generator enumerates in the same declared j,d,i order; compare every location.
    allowed={l for j,d,i,l in terms if d==word[j+32]};need(len(cs)==len(set(cs)) and all(i in allowed for i in cs),'selection')
    fpath=ROOT/(arm+'.csv');raw=list(csv.DictReader(fpath.open()));need(len(raw)==59+len(cs),'rows')
    for a0,b0 in zip(rr[45:],raw[:59]):need(all(a0[k]==b0[k]for k in ('x','y','angle')),'host changed')
    for q,l in zip(raw[59:],cs):
        x,y,z=pts[l];need(abs(F(q['x'])-(x+regx-W/2))<F(1,10**14) and abs(F(q['y'])-(W/2-y-regy))<F(1,10**14),'wrong registered point')
        need(abs(iv.cos(I(q['angle']))-(I(12)/13 if z else I(1)))<I('1e-14')and abs(iv.sin(I(q['angle']))-(-I(5)/13 if z else I(0)))<I('1e-14'),'wrong orientation')
    actual,_=routes(raw);need(actual==receipt['verified_witness'],'metric mismatch')
    return dict(uniform_closed_origin_boxes=J*J*16,common_square_cell_side=str(2*r),histogram=dict(sorted(hist.items())),uniform_upper=max(hist),true_mixed_material_or_control=len(cs),merged_literal_count=len(raw),csv_sha=hashlib.sha256(fpath.read_bytes()).hexdigest())
if __name__=='__main__':
    rr=source(sys.argv[1]);print(json.dumps({arm:verify(arm,rr)for arm in ('mixed','upright','inclined')},indent=2))

