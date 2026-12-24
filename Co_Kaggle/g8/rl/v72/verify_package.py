"""Verify lossless V72 evidence transport and optionally restore exact artifacts.

The package contains synthetic FIT/CAL arrays only (no raw independent labels).
Standard library; no simulation, training, or independent scenario rerun.
"""
import argparse, hashlib, io, json, pathlib, shutil, subprocess, sys, tarfile, tempfile
ROOT=pathlib.Path(__file__).resolve().parent
def sha(data):
    return hashlib.sha256(data).hexdigest()
def restore(out):
    manifest_bytes=(ROOT/'PACKAGE_MANIFEST.json').read_bytes()
    m=json.loads(manifest_bytes);entries={r['path']:r for r in m['files']}
    t=json.loads((ROOT/'evidence/transport-manifest.json').read_text())
    extra=json.loads((ROOT/'evidence/supplemental-source.json').read_text())
    assert sha(manifest_bytes)==t['original_package_manifest_sha256']==extra['original_package_manifest_sha256']
    assert len(entries)==m['file_count_excluding_manifest']==97
    stream=io.BytesIO()
    for part in t['parts']:
        data=(ROOT/part['path']).read_bytes()
        assert len(data)==part['bytes'] and sha(data)==part['sha256']
        stream.write(data)
    assert stream.tell()==t['transport_archive_bytes'] and sha(stream.getvalue())==t['transport_archive_sha256']
    stream.seek(0)
    out.mkdir(parents=True,exist_ok=False)
    seen=set()
    with tarfile.open(fileobj=stream,mode='r:gz') as archive:
        for member in archive:
            name=member.name
            assert member.isfile() and name in t['restores'] and name not in seen;seen.add(name)
            path=pathlib.PurePosixPath(name)
            assert not path.is_absolute() and '..' not in path.parts
            b=archive.extractfile(member).read()
            pin=t['restores'][name]
            assert len(b)==pin['bytes']==entries[name]['bytes'] and sha(b)==pin['sha256']==entries[name]['sha256']
            p=out/path;p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as f:f.write(b)
    assert seen==set(t['restores'])
    for name,pin in entries.items():
        dest=out/name
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,dest)
        assert dest.stat().st_size==pin['bytes'] and sha(dest.read_bytes())==pin['sha256']
    (out/'PACKAGE_MANIFEST.json').write_bytes(manifest_bytes)
    for name,pin in extra['files'].items():
        assert name not in entries
        dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dest);assert sha(dest.read_bytes())==pin
    subprocess.run([sys.executable,'-B',str(out/'verify_training_archive.py'),str(out/'training_data_synthetic_fit_cal.zip'),'--index',str(out/'records/training_data_index.json')],check=True)
    print(f'Verified and restored {len(entries)} original exact payloads + {len(extra["files"])} supplemental source dependency. No held-out arrays.')
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--unpack',type=pathlib.Path,help='restore original package into a new directory')
    args=parser.parse_args()
    if args.unpack:restore(args.unpack.resolve())
    else:
        with tempfile.TemporaryDirectory() as name:restore(pathlib.Path(name)/'restored')
if __name__=='__main__':main()
