from fan import *
receipt={}
for name,(angles,phase) in cases2.items():
 for mode in [False,True]+(['deep'] if name=='left15' else []):
  rows=bankfan(0,angles[0],phase[0],mode)+bankfan(1,angles[1],phase[1],mode);z=upper(rows);receipt[f'{name}_{mode}']=z;print(name,mode,z['upper'],flush=True)
Path('screen.json').write_text(json.dumps(receipt,indent=2))
