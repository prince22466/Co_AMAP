import json
from pathlib import Path
r=Path(__file__).parent.parent;nb=json.load(open(r/'V84_flow_conf.ipynb'));last=nb['cells'][1];src=''.join(last['source']);mark='smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()';assert mark in ''.join(nb['cells'][2]['source'])
src=src+'\n'+(r/'round4/lp_dispatch.py').read_text()+'\n';last['source']=src.splitlines(keepends=True);compile(src,'V85_lp','exec');(r/'V85_lp.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
base=json.load(open(r/'round3/flow_conf.json'))
for name,delta in {'lp_native':{'r4_lp':True,'r4_model':'native','r4_phase':'core','r4_floor_share':.025,'r4_horizon':6,'r4_gain':.005,'r4_terminal_tol':.03},'lp_rom':{'r4_lp':True,'r4_model':'rom','r4_phase':'core','r4_floor_share':.025,'r4_horizon':6,'r4_gain':.005,'r4_terminal_tol':.03,'rom_full':True,'rom_trend':.4,'rom_adapt':.03},'lp_close':{'r4_lp':True,'r4_model':'rom','r4_phase':'close','r4_floor_share':.08,'r4_horizon':6,'r4_gain':.005,'r4_terminal_tol':.03,'rom_full':True,'rom_trend':.4,'rom_adapt':.03,'r4_vac_K':.7}}.items():
 (r/'round4'/f'{name}.json').write_text(json.dumps(base|delta,indent=2))
