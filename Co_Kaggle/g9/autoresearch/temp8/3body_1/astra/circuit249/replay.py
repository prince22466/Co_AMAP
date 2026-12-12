import os,subprocess as sp,sys,json
from pathlib import Path
import numpy as np
from verify import layouts,cover
def run(cmd):return sp.check_output(list(map(str,cmd)),text=True).strip()
def q(*a):return run(['./c',*a]);
if __name__=='__main__':
 src=sys.argv[1];r={};run(['g++','-std=c++17','-O3','circuit.cpp','-o','c']);run(['g++','-std=c++17','-O3','cover.cpp','-o','cover']);r['selection']=run([sys.executable,'setup.py',src]);r['single']={};r['paired']={};r['toy_frozen']=q('toyloop','upperfrozen','.025','32');toy=np.loadtxt('toy_input.txt');np.savetxt('toy_input_strict.csv',toy,fmt='%.17g',header='x,y,angle',delimiter=',',comments='');
 for name in ['toyloop','loop0','loop1','loop2']:
  z={str(rad):q(name,'upper',rad,32) for rad in [.025,.04,.075]};q(name,'pool',.025 if name=='toyloop' else .075);z['finite']=json.loads(run([sys.executable,'select.py',name]));r['single'][name]=z
 for a,b in [('0','1'),('0','2'),('1','2')]:
  n,m='loop'+a,'loop'+b;pair='pair'+a+b;z={};run([sys.executable,'pair.py',a,b]);z['finite']=json.loads(run([sys.executable,'select.py',pair]));
  for rad in [.015,.025]:
   q(n,'cells',rad,32,m);q(m,'cells',rad,32,n);z[str(rad)]=run(['./cover',n,m]);z['replayed_'+str(rad)]=cover([a,b]);
  r['paired'][pair]=z
 r['verifier']=layouts(src);print(json.dumps(r,indent=2))
