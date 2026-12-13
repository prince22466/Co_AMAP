from search import *
w=generate(read(sys.argv[1]),L,margin=-1000)
np.savetxt('all875.csv',w,delimiter=',',header='x,y,angle,microtile,kind',comments='',fmt=['%.17g']*3+['%d']*2)
for tag,q,f in [('center',w[w[:,4]==0],.5),('joint',w,.5),('guard',w,.475)]:
 a=q[:,2];x,y=q[:,:2].T;h=f*(abs(np.cos(a))+abs(np.sin(a)));ok=np.minimum.reduce([x,y,L-x,L-y])>=h-0.00004;q=q[ok];pos,v,mc,b,A=markers(q,L,half=f);print(tag,len(q),b,v.sum()//mc);Path(tag+'_dual.json').write_text(json.dumps(np.c_[pos,v].tolist()))
