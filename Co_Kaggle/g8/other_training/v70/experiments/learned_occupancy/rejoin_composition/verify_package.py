"""Verify lossless archive transport and optionally reconstruct an isolated handoff."""
import argparse, hashlib, io, json, pathlib, tarfile

def digest(b):
    return hashlib.sha256(b).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unpack", type=pathlib.Path, help="new directory for exact original handoff")
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parent
    m = json.loads((root / "transport-manifest.json").read_text())
    stream = io.BytesIO()
    for part in m["parts"]:
        payload = (root / part["name"]).read_bytes()
        assert len(payload) == part["size"] and digest(payload) == part["sha256"]
        stream.write(payload)
    assert stream.tell() == m["archive_size"]
    assert digest(stream.getvalue()) == m["archive_sha256"]
    stream.seek(0)
    with tarfile.open(fileobj=stream, mode="r:gz") as archive:
        actual = {}
        for member in archive:
            path = pathlib.PurePosixPath(member.name)
            assert not path.is_absolute() and ".." not in path.parts
            if member.isdir():
                continue
            assert member.isfile() and str(path) not in actual
            blob = archive.extractfile(member).read()
            actual[str(path)] = digest(blob)
        assert actual == m["member_sha256"]
        for rel in m["visible_exact_members"]:
            assert digest((root / rel).read_bytes()) == actual[rel]
        if args.unpack:
            args.unpack.mkdir(parents=True, exist_ok=False)
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                target = args.unpack / pathlib.PurePosixPath(member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                payload = archive.extractfile(member).read()
                with target.open("xb") as file:
                    file.write(payload)
    print(f"Verified archive {m['archive_sha256']}, {len(actual)} files.")

if __name__ == "__main__":
    main()
