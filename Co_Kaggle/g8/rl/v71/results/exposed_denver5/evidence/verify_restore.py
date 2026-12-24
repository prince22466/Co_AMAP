"""Verify lossless V71 exposed-development trace transport or restore exact gzip files.

Standard-library only. Transport is baseline gzip plus copy/literal delta bytes,
not a new encoding of the measured CSV. Checks both encoded and original SHA256.
"""
import argparse, hashlib, io, json, pathlib, struct, tarfile, zlib
ROOT=pathlib.Path(__file__).resolve().parent
def sha(data):
    return hashlib.sha256(data).hexdigest()
def decode(base,encoded,expected_size):
    raw=zlib.decompress(encoded);out=bytearray();i=0
    while i<len(raw):
        kind=raw[i]
        if kind==ord('L'):
            n=struct.unpack_from('!I',raw,i+1)[0];start=i+5;end=start+n
            assert end<=len(raw)
            out.extend(raw[start:end]);i=end
        elif kind==ord('C'):
            off,n=struct.unpack_from('!II',raw,i+1);assert off+n<=len(base)
            out.extend(base[off:off+n]);i+=9
        else:raise ValueError("Invalid delta opcode")
        assert len(out)<=expected_size
    assert len(out)==expected_size
    return bytes(out)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--unpack',type=pathlib.Path,help='restore exact original gzip files into a new directory')
    args=parser.parse_args();m=json.loads((ROOT/'transport.json').read_text())
    stream=io.BytesIO()
    for part in m['parts']:
        data=(ROOT/part['path']).read_bytes()
        assert len(data)==part['bytes'] and sha(data)==part['sha256']
        stream.write(data)
    assert stream.tell()==m['archive_bytes'] and sha(stream.getvalue())==m['archive_sha256']
    stream.seek(0)
    by_name={q['member_path']:q for q in m['files']};assert len(by_name)==len(m['files'])
    encoded={}
    with tarfile.open(fileobj=stream,mode='r:gz') as archive:
        for member in archive:
            assert member.isfile() and member.name in by_name and member.name not in encoded
            b=archive.extractfile(member).read();q=by_name[member.name]
            assert len(b)==q['encoded_bytes'] and sha(b)==q['encoded_sha256'];encoded[member.name]=b
    assert set(encoded)==set(by_name)
    restored={}
    # Restore native base and other literal gzip evidence first.
    for q in m['files']:
        name=q['restore_path'];path=pathlib.PurePosixPath(name)
        assert not path.is_absolute() and '..' not in path.parts
        if q['encoding']=='identity':
            b=encoded[q['member_path']]
            assert len(b)==q['bytes'] and sha(b)==q['sha256'];restored[name]=b
    for q in m['files']:
        if q['encoding']=='identity':continue
        assert q['encoding']=='zlib-copy-literal-v1'
        b=decode(restored[q['base_path']],encoded[q['member_path']],q['bytes'])
        assert sha(b)==q['sha256'];restored[q['restore_path']]=b
    assert len(restored)==len(m['files'])
    if args.unpack:
        args.unpack.mkdir(parents=True,exist_ok=False)
        for name,data in restored.items():
            dest=args.unpack/name;dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:f.write(data)
    print(f'Verified {len(restored)} exact original gzip artifacts, {sum(len(x) for x in restored.values())} bytes; archive {m["archive_sha256"]}')
if __name__=='__main__':main()
