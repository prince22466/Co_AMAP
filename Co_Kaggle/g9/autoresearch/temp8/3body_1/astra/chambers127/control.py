from work import *
def main():
 a=.22;left=np.array([[.5,.5,1,0],[.5,1.56,1,0],[.5,2.63,1,0],[1.9,.61,math.cos(a),math.sin(a)]],float)
 r=left.copy();r[:,1]=3.25-r[:,1];r[:,3]*=-1;r[-1,0]+=1.7
 w=C(left,len(left));z=C(r,len(r));p=left[np.argsort(-left[:,0])];q=r[np.argsort(-r[:,0])];q[:,2]*=-1
 f=J(p,4,q,4,max(w,z),100)
 for name,t in [('straight',w+z+3e-7),('face',f)]:
  v=q.copy();v[:,0]=t-v[:,0];all=np.vstack((p,v));np.savetxt('toy_'+name+'.csv',out(all),delimiter=',',header='x,y,angle',comments='',fmt='%.17g')
 return dict(straight=w+z+3e-7,profile=f)
if __name__=='__main__':print(main())
