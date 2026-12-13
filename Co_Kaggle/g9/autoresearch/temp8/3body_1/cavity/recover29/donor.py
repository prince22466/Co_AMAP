"""Read one contiguous donor only; stop exactly at the last requested square."""
from pathlib import Path
import io,csv,numpy as np
def read28(src):
    n=28
    with src.open('rb') as f:
        header=f.readline(); prefix=[]
        for line in f:
            if line.split(b',',2)[1]==b'28':
                prefix=[line]+[next(f) for _ in range(n-1)];break
    assert len(prefix)==28 and all(row.split(b',',2)[1]==b'28' for row in prefix)
    blob=header+b''.join(prefix); rows=list(csv.DictReader(io.StringIO(blob.decode())))
    assert [int(r['square_id']) for r in rows]==list(range(n))
    return np.array([[float(r[k]) for k in ['x','y','angle']] for r in rows]),blob
