"""n212 one extra Hall tier. Deterministic one-worker cap, no constructive fitter."""
import time,resource
start=time.monotonic()
from pathlib import Path
import sys,subprocess,tempfile,hashlib,json
sys.path.insert(0,str(Path.cwd()))
from ..astra63_birthbound212.replay import Q,table,rnd,normal,pins,sha
here=Path(__file__).resolve().parent
def parse(x):
    v=x.split();assert len(v)%2==0
    return {k:int(a)for k,a in zip(v[::2],v[1::2])}
def main():
    raw='20000 10000 10000 6\n'+''.join('%d %d %d %d\n'%(rnd(x),rnd(y),*normal(a))for x,y,a in Q)
    raw+='20000 1 '+table(Q,[],10000,10000)
    with tempfile.TemporaryDirectory()as d:
        exe=Path(d)/'hall6'
        subprocess.run(['g++','-std=c++17','-O3','-march=native',str(here/'continue.cpp'),'-o',str(exe)],check=True,timeout=10)
        p=subprocess.Popen([exe],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        p.stdin.write(raw);p.stdin.close()
        lines=[]
        for line in p.stdout:
            print(line,end='',flush=True);lines.append(line)
        assert p.wait(timeout=1)==0
    status=lines[-8].strip().split()[1];cases=[]
    for r in lines[1:-8]:
        t=r.split()
        if t[0]=='candidate':
            b=t.index('paid')
            c=dict(minimal_core=list(map(int,t[3:b])),departures=list(map(int,t[b+1:])),seats=[],missing_returns=7-int(t[1]),fit_ready=False)
            cases.append(c)
        else:
            assert t[0]=='seat'
            c['seats'].append(dict(zip(['cell_x','cell_y','xmin','xmax','ymin','ymax','bins','selected_bin'],map(int,t[1:]))))
    assert len(cases)<=12
    for v in cases:
        assert len(v['departures'])==6 and len(v['seats'])+v['missing_returns']==7
        assert all(t['bins']&(1<<t['selected_bin'])for t in v['seats'])
    obj=dict(status=status,seat_grid=parse(lines[0]),unit=1000000,center=[[rnd(x),rnd(y)]for x,y,a in Q],
             angular_centers='(k-32)*pi/128, radius pi/256',host_dxy_rad='.010',seed=0,
             width=15,pins=pins,cases=cases,work=parse(lines[-7]),tier=list(map(parse,lines[-6:])))
    file=Path(sys.argv[1])if len(sys.argv)>1 else here/'continue.json'
    file.write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
    u=[resource.getrusage(k)for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    print(sha(file),'CPU',sum(r.ru_stime+r.ru_utime for r in u),'elapsed',time.monotonic()-start,'peak KiB',max(r.ru_maxrss for r in u))
if __name__=='__main__':main()

