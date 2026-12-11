import json,csv,math,sys
from fractions import Fraction as F
from pathlib import Path
o=Path(sys.argv[1]);p=json.loads((o/'partition.json').read_text());q=list(csv.DictReader((o/'lower.csv').open()))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="876" height="452" viewBox="0 0 876 452" role="img" aria-labelledby="title"><title id="title">An exact two-residue marker cover, but only 16 of 17 physical squares</title><rect width="100%" height="100%" fill="#f7f8f6"/><g font-family="system-ui, sans-serif" fill="#192d38">']
def txt(x,y,s,size=14):svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')
def poly(points,col):svg.append('<polygon points="'+' '.join(f'{x:.4f},{y:.4f}' for x,y in points)+f'" fill="{col}" stroke="#345160" stroke-width="1"/>')
txt(28,36,'A marker cover can be exact without giving a packing',26)
txt(28,70,'Marker phase: all 13 cells pass',17);txt(470,70,'Finite square: the best possible lift is 16',17)
M=292;D=.65
for cell in p['partition']:
 poly([(42+(float(F(x))-D)/(1-D)*M,385-(float(F(y))-D)/(1-D)*M) for x,y in cell['polygon']],['','#80b5b2','#c9e6d9'][cell['net']])
B=4.69
poly([(482,93),(482+M,93),(482+M,385),(482,385)],'#fff')
for i,r in enumerate(q):
 x,y,a=map(float,(r['x'],r['y'],r['angle']));c=math.cos(a);s=math.sin(a)
 poly([(482+(x+(.5*h*c-.5*k*s))/B*M,385-(y+(.5*h*s+.5*k*c))/B*M)for h,k in [(-1,-1),(1,-1),(1,1),(-1,1)]], '#cf805c' if i<2 else '#c6d3db')
txt(28,413,'Dark = one deficit; light = two.');txt(28,435,'The torus parameterizes measuring phases only.',13)
txt(470,413,'14 upright + 2 tilted. All 1,296 examined lifts ruled out for 17.',13)
txt(470,435,'Diagnostic wall side 4.69; actual packing width 4.65235.',13)
(o/'phase_lift.svg').write_text(''.join(svg+['</g></svg>']))
