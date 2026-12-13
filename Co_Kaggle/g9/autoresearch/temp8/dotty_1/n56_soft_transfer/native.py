"""Checkpointed unchanged n26 continuation schedule with a universal zero-force broad phase."""
import argparse,json,math,resource,subprocess,tempfile,time
from pathlib import Path
from autoresearch.temp8.dotty_1.n86_cavity.cavity import save
ROOT=Path(__file__).parent
ARMS=('rounded','hard','equal_area_growth')
CAP=180.
SEEDS=20
BASE=5602501

def ck(D,i):return D/f'chunk{i:02}.txt'

def generate(D,lo=0,hi=20):
    D.mkdir(parents=True,exist_ok=True)
    time_data={}
    times=D.parent/'native_cpu.json'
    if times.exists():time_data=json.loads(times.read_text()).get('chunks',{})
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'shape_runner'
        subprocess.run(('c++','-std=c++17','-O3','-fopenmp',str(ROOT/'shape.cpp'),'-o',str(path)),check=True)
        a=subprocess.run([str(path),'--check'],capture_output=True,text=True,check=True)
        test=float(a.stdout);print('signed distance derivative check',test,flush=True)
        (D/'gradient_check.txt').write_text(repr(test)+'\n')
        for q in range(lo,hi,4):
            path0=ck(D,q)
            if path0.is_file():
                assert str(q)in time_data, ('complete canonical trace has missing CPU receipt',q)
                continue
            used=math.fsum(t for r in time_data.values()for _,_,t,_ in r['runs'])
            if used>=CAP-1:
                save(D.parent/'cap_status.json',dict(reason='remaining CPU budget exhausted',completed_chunks=sorted(time_data),cpu=used))
                break
            def limit():
                cap=math.floor(CAP-used)
                resource.setrlimit(resource.RLIMIT_CPU,(cap,cap))
            now=time.monotonic()
            try:
                R=subprocess.run([str(path),str(q),'4'],capture_output=True,text=True,check=True,timeout=40.,preexec_fn=limit)
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as e:
                save(D.parent/'cap_status.json',dict(reason='native wall/CPU cap or process exit',error=str(e),time_of_partial=time.monotonic()-now,completed_chunks=sorted(time_data),completed_cpu=used))
                print('finite/cap stopped',q,str(e),flush=True)
                break
            elapsed=time.monotonic()-now
            raw=[];timers=[];heads=[]
            for l in R.stdout.splitlines():
                p=l.split()
                if p[0]=='RUN':
                    heads.append((int(p[1]),int(p[2])))
                    timers.append((int(p[1]),ARMS[int(p[2])],float(p[3]),int(p[4])))
                    raw.append(' '.join([*p[:3],p[4]]))
                else:raw.append(l)
            assert len(raw)==96 and heads==[(s,k)for s in range(q,q+4)for k in range(3)]
            time_data[str(q)]=dict(elapsed=elapsed,runs=timers)
            save(times,dict(chunks=time_data))
            path0.write_text('\n'.join(raw)+'\n')
            tot=math.fsum(t for r in time_data.values()for _,_,t,_ in r['runs'])
            print('chunk',q,'finished; accumulated native thread CPU',round(tot,3),'sec',flush=True)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("out",type=Path)
    a.add_argument('--part',type=int,choices=(0,4,8,12,16));z=a.parse_args()
    generate(z.out/'native_chunks',z.part,z.part+4)if z.part is not None else generate(z.out/'native_chunks')
if __name__=='__main__':main()
