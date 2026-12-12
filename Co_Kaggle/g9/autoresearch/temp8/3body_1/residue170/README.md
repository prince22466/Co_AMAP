# n170: a fixed five-residue menu fails a necessary count

At W₀=10+5d, d=1/√2, two synthetic formulas give 170 (no pose or
parser run). Center a 12×5 rectangle of 45° unit cells along x+y
and y−x. It has |x+y−W₀|≤12d, |y−x|≤5d. Ordinary T4 upright
stairs at SW/NE and T9 at NW/SE clear it since 12d≤W₀−5 and
5d=W₀−10. Adjacent legs sum to 13<W₀ and 17d<W₀. Count
60+20+90=170. Alternatively the same construction at W=5+5d
with 5×5 cells and four T4 corners gives 65. Add five one-unit
frames with 17,19,21,23,25 upright units (two adjacent new strips
with the corner counted once). Both widths tie 13.53553390593275
to roundoff.

The separate alternative at W=13.528 calls for 165 upright units
and five diamonds with centers congruent to (.264+u,.264+v) modulo
integer translations. In order, the five offsets are (0,0), (.18,0),
(−.18,0), (0,.18), (0,−.18). Take the lattice phase (.999,.869).
Each coordinate is in (.528,1), hence 13²=169 lattice points lie
inside the box. Write A=|.999−.764−u|, B=|.869−.764−v|. Since A
and B are below ½, the four closest lattice-corner candidates have
L¹ distances 1±A±B. Other points are too far. A diamond contains
exactly those with distance <d. The counts are 1,0,2,1,1.

All comparisons are strict; a sufficiently small generic phase shift
keeps the counts and avoids upright edges. Each upright then needs
a distinct additional interior point. Thus at most 164 fit. This
excludes only these five residues with otherwise upright material,
not any other choice of residues or unrestricted n170.

Replay: `sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json`.
