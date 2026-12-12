"""Replay adapter: unchanged verify() and group() from the frozen helper."""
import csv, io
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle
def verify(byte, n):
    direct = list(csv.DictReader(io.StringIO(byte.decode())))
    results = {}
    for key in ['decimal', 'round_trip', 'default']:
        d = direct if key == 'decimal' else pd.read_csv(io.BytesIO(byte), float_precision=None if key == 'default' else key).astype(str).to_dict('records')
        _, s, L, reason = evaluate_single_puzzle(n, d)
        results[key] = {'side': L, 'reason': reason, 'score': s}
    return results

def group(source, n):
    with source.open('rb') as f:
        head = f.readline()
        prefix = ','.encode() + str(n).encode() + b','
        rows = [line for line in f if line.split(b',', 2)[1] == str(n).encode()]
        assert len(rows) == n
    return head + b''.join(rows)

