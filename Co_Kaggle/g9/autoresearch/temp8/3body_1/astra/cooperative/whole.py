from coop import *
n=int(sys.argv[1]);L=float(sys.argv[2]);sec=float(sys.argv[3]);tag=sys.argv[4]
p=files(n,L);ang=np.median((p[np.abs(np.sin(2*p[:,2]))>.12,2]+np.pi/4)%(np.pi/2)-np.pi/4) if tag!='axis' else 0
site=(0.,L/2,L/2,float(ang));r,w=solve(p,L,site,(.18,0.),sec,enthalf=L/2,minimum=1.,full=True)
print(n,L,tag,r,flush=True)
Path(f'whole_{n}_{tag}.json').write_text(json.dumps(dict(donor=n,target=n+1,L=L,entrant_angle=float(ang),max_center_change_per_axis=.18,full_box_entrant=True,run=r),indent=2)+'\n')
if w is not None:
    np.savetxt(f'verified_{n+1}_whole_{tag}.csv',w,delimiter=',',header='x,y,angle',comments='',fmt='%.16g')
