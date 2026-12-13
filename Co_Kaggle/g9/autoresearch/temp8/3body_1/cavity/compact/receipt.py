"""Re-read and validate exact source/final CSV bytes on three pinned routes."""
import hashlib,json,sys
from decimal import Decimal as D
from pathlib import Path
from transfer_patch import group,verify

def main(src,out):
    rd=lambda f:json.loads((out/f).read_text());tr=rd('transfer_patch.json');sel=rd('selection.json');prec=rd('precision.json');gate=rd('fixture.json');n=tr['n'];final=next(x for x in prec if 'file' in x and x['input']=='relocated' and x['clearance']==1e-12);bb=(out/final['file']).read_bytes();assert hashlib.sha256(bb).hexdigest()==final['sha256']
    old=verify(group(src,n),n);new=verify(bb,n);assert new==final['v20'] and old==tr['source_v20'] and all(x['reason']=='ok' for report in [new,old] for x in report.values()); delta={k:str(D(new[k]['side'])-D(old[k]['side'])) for k in old};strict=[x for x in tr['rows'] if not x['loose_control']];loose=tr['rows'][-1];assert len(strict)==6 and loose['accepted'] and len(gate[-1]['necessary_face_changes'])>0
    r={'n':n,'screened_patches':sum(len(z['trials']) for z in sel['counts']),'release_only_room':sel['selected_patch']['room'],'strict_target':tr['target'],'strict_statuses':[x['status'] for x in strict],'strict_offers':sum(bool(x.get('incumbent_improved')) for x in strict),'loose_v20':loose['v20'],'original_v20':old,'tightened_v20':new,'tightened_minus_original_per_route':delta,'moved_patch_max':loose['actual_max_patch_center_move'],'moved_background_max':loose['actual_max_background_center_move'],'changed_bearings':loose['changed_bearings'],'necessary_face_changes':loose['necessary_face_changes'],'diagnostic_final_sha256':final['sha256']};s=json.dumps(r,indent=2);(out/'summary.json').write_text(s+'\n');print(s)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
