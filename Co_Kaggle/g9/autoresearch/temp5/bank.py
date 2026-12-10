"""Inventory existing full and nearly full layouts for the five Temp 5 sizes."""

import csv
import mmap
from pathlib import Path
import re
import subprocess

import numpy as np

from autoresearch.common.geometry import HEADER
from autoresearch.common.polish import decimal_rows, normalize, spans
from autoresearch.temp3.prepare_requested import signature
from autoresearch.temp5.setup import BASELINE, ROOT, targets


def archive_files():
    result = subprocess.run(['rg', '--files', 'autoresearch/temp1', 'autoresearch/temp2', 'autoresearch/temp3',
                             'autoresearch/temp4', '-g', '*.csv', '-g', '!**/deps/**', '-g', '!**/packages/**',
                             '-g', '!**/.sat/**', '-g', '!**/shards/**'], check=True, capture_output=True)
    return [BASELINE, *(Path(item) for item in result.stdout.decode('utf-8').splitlines()),
            *sorted(ROOT.glob('*/offers.csv'))]


def read_selected(path, wanted):
    ids = b'|'.join(str(n).encode('ascii') for n in sorted(wanted))
    pattern = re.compile(rb'^[0-9]+,(' + ids + rb'),([0-9]+),[^\r\n]+', re.M)
    gathered = {}
    previous_n = None
    previous_rows = []
    with path.open('rb') as file:
        header = file.readline().decode('utf-8-sig', errors='replace').strip()
        if header.split(',') != HEADER:
            return gathered
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for match in pattern.finditer(data):
                n, i = int(match[1]), int(match[2])
                if n != previous_n and previous_n is not None:
                    if len(previous_rows) == previous_n:
                        gathered[previous_n] = previous_rows
                    previous_rows = []
                previous_n = n
                fields = match[0].decode('ascii').split(',')
                if int(fields[0]) != n*(n-1)//2+i or i != len(previous_rows) or len(fields) != 6:
                    return {}
                previous_rows.append(tuple(fields[3:]))
            if previous_n is not None and len(previous_rows) == previous_n:
                gathered[previous_n] = previous_rows
    return gathered


def read_slabs():
    path = ROOT / 'slab_run/seeds.txt'
    if not path.exists():
        return
    with path.open(encoding='ascii') as file:
        for line in file:
            n, _, label, count = line.split()
            pose = np.asarray([file.readline().split() for _ in range(int(count))], dtype=float)
            yield int(n), f'{path.as_posix()}#{label}', pose


def build():
    target_rows = targets()
    sides = {int(row['n']): float(row['incumbent_side']) for row in target_rows}
    banks = {n: {} for n in sides}
    wanted = {n-k for n in sides for k in (0, 1, 2)}

    def register(n, source, pose):
        pose = normalize(pose)
        if not np.isfinite(pose).all():
            return
        length = float(max(spans(pose)))
        if length > sides[n] + .10:
            return
        key = signature(pose)
        old = banks[n].get(key)
        if old is None or length < old[0]:
            banks[n][key] = length, source, pose

    files = archive_files()
    for path in files:
        for m, rows in read_selected(path, wanted).items():
            pose = np.asarray(rows, dtype=float)
            for n in sides:
                if m <= n <= m+2:
                    register(n, path.as_posix(), pose)
    for n, label, pose in read_slabs():
        register(n, label, pose)

    directory = ROOT / 'bank'
    directory.mkdir(exist_ok=False)
    with (directory / 'manifest.csv').open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(('n', 'label', 'source', 'count', 'side'))
        for n in sides:
            published = next(float(row['published_side']) for row in target_rows if int(row['n'])==n)
            print(f'n={n}: {len(banks[n])} distinct local seeds from {len(files)} CSV files', flush=True)
            with (directory / f'rows_{n}.txt').open('x', encoding='ascii', newline='\n') as seed_file:
                for missing, keep in ((0, 14), (1, 14), (2, 8)):
                    candidates = sorted((x for x in banks[n].values() if len(x[2])==n-missing), key=lambda x:x[0])
                    for j, (length, source, pose) in enumerate(candidates[:keep]):
                        label = f'bank_{n}_{missing}_{j}'
                        writer.writerow((n,label,source,len(pose),f'{length:.15f}'))
                        seed_file.write(f'{n} {published+1e-6:.15f} {label} {len(pose)}\n')
                        seed_file.writelines(' '.join(row)+'\n' for row in decimal_rows(pose))


if __name__ == '__main__':
    build()
