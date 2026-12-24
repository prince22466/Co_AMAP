"""Rebuild the exact experimental V72 notebook from reviewed V71 and restored artifacts."""
import argparse,hashlib,pathlib,subprocess,sys
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=pathlib.Path,required=True,help='checkout with exact selected V71 notebook')
    parser.add_argument('--artifacts',type=pathlib.Path,required=True,help='directory produced by verify_package.py --unpack')
    parser.add_argument('--out',type=pathlib.Path,required=True)
    a=parser.parse_args();r=a.artifacts.resolve();o=a.out.resolve()
    if o.exists() or o.with_suffix('.build.json').exists():raise ValueError('Refuse to overwrite existing notebook or receipt')
    base=a.repo.resolve()/'Co_Kaggle/g8/submissions/submission-nb - Version 71.ipynb'
    assert sha(base)=='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
    args=[sys.executable,'-B',str(r/'integration/build_notebook.py'),'--base',str(base),'--approved-v71-sha',sha(base),'--model',str(r/'records/model.json'),'--output',str(o),
      '--learned-runtime',str(r/'source/occupancy_model_v72.py'),'--learned-runtime-sha256','330761da4dd3754077892c650acfacf1990de153f70130de2690c854d81e4f2c',
      '--filter-runtime',str(r/'source/occupancy_model_v72_filter.py'),'--event-runtime',str(r/'source/event_filter.py'),
      '--reliability-runtime',str(r/'source/occupancy_model_v72_reliability.py'),'--final-runtime',str(r/'integration/occupancy_model_v72_final_guarded.py'),
      '--runtime-guard-correction',str(r/'integration/runtime_guard_correction.json'),'--approved-runtime-guard-correction-sha','1db2fd943ab663e41a41cb28869c3ec39819ba92dd876cdd60fc764ab5ea6d93']
    subprocess.run(args,check=True)
    assert sha(o)=='bbdef2fa390bd8aae36049712f8d12a1057ce7fd429da914cb3e85f382ac8f2f'
    assert sha(o.with_suffix('.build.json'))=='e9bebfc0516a98d75c15c8e6bfbef7f5f7ba4993b331e154146e3960d0ef5e48'
    print('Exact corrected research notebook and build receipt reproduced.')
if __name__=='__main__':main()
