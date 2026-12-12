"""Generate the bounded rotated-crop pilot from the verified S13 source."""
import csv
from pathlib import Path
from portfolio import read, side

def main():
    poses = read(Path("s13.csv"))
    targets = {}
    with open("gaps.csv", newline="") as stream:
        for record in csv.DictReader(stream):
            n = int(record["n"])
            if n in poses:
                incumbent = side(poses[n])
                frontier = float(record["reported_frontier_side"])
                if incumbent > frontier + 1e-8:
                    targets[n] = ((incumbent - frontier) / n**0.5, incumbent, frontier)
    for n in sorted(targets, key=targets.get, reverse=True)[:12]:
        _, incumbent, frontier = targets[n]
        for m in range(n, n + 33):
            if m not in poses:
                continue
            print(m, n, incumbent, frontier)
            for pose in poses[m]:
                print(*pose)

if __name__ == "__main__":
    main()
