"""Reassemble exact aggregate-only payloads and verify frozen research receipts."""
import argparse, hashlib, io, json, pathlib, shutil, subprocess, sys, tarfile, tempfile
ROOT=pathlib.Path(__file__).resolve().parent
def sha(data):
    return hashlib.sha256(data).hexdigest()
def restore(out):
    m=json.loads((ROOT/"transport-manifest.json").read_bytes())
    original=(ROOT/"package-manifest.json").read_bytes()
    assert sha(original)==m["original_package_manifest_sha256"]
    manifest=json.loads(original)["files"]
    stream=io.BytesIO()
    for part in m["parts"]:
        payload=(ROOT/part["path"]).read_bytes()
        assert len(payload)==part["size"] and sha(payload)==part["sha256"]
        stream.write(payload)
    assert stream.tell()==m["archive_size"] and sha(stream.getvalue())==m["archive_sha256"]
    stream.seek(0)
    out.mkdir(parents=True,exist_ok=False)
    with tarfile.open(fileobj=stream,mode="r:gz") as ar:
        seen=set()
        for member in ar:
            name=member.name
            assert member.isfile() and name in m["restores"] and name not in seen;seen.add(name)
            payload=ar.extractfile(member).read()
            assert sha(payload)==m["restores"][name]==manifest[name]
            (out/name).write_bytes(payload)
        assert seen==set(m["restores"])
    for name,pin in manifest.items():
        dest=out/name
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,dest)
        assert sha(dest.read_bytes())==pin
    (out/"package-manifest.json").write_bytes(original)
    subprocess.run([sys.executable,"-B",str(out/"verify_archive.py")],check=True)
    print(f"Restored and verified {len(manifest)} original aggregate/metadata payloads.")
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unpack",type=pathlib.Path,help="new directory for exact original package")
    args=parser.parse_args()
    if args.unpack:
        restore(args.unpack.resolve())
    else:
        with tempfile.TemporaryDirectory() as name:
            restore(pathlib.Path(name)/"restored")
if __name__=="__main__":
    main()
