from cross import *
def main():
 p=source(sys.argv[1],82);h=(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))/2;levels=[]
 for j in (0,1):
  edges=sorted(zip(p[:,j]-h,p[:,j]+h));prev=-1;ll=[]
  for a,b in edges:
   if prev>0 and a-prev>1e-8:ll.append((prev+a)/2)
   prev=max(prev,b)
  assert len(ll)==1;levels+=ll
 a,b=levels;out=[]
 for i,pr in enumerate([[a,b,0,0],[a,b,1.42,0]]):
  r=run(p,L,pr,'collar'+str(i));out.append(r);print(i,r['gate'],r.get('total'),r.get('axis_infill'),r.get('tilted_infill'),flush=True)
 pathlib.Path('collar.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
