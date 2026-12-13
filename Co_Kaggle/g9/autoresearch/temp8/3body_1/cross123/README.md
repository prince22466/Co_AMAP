# Two exact 50s do not merge into 123 at 11 + 4/7

These are generated controls, not a submission. The 3–4–5 bearing and
tooth offsets come from the earlier S13-informed tooth171 m=7 model.
No layouts were read. Both component squares pass all pair and wall
tests individually, but their proposed merge fails two different tests.

Let h=4/7, L=7+h and W=11+h. In [0,L]² use T4 grids of ten upright
units at SW and NE and T3 grids of six at NW and SE. A Tm grid uses
nonnegative integer offsets i,j inward from a corner, i+j<m. Add the
upright with lower-left (3,1) and its opposite. The sixteen tilted
squares use axes (-4,3)/5, (3,4)/5 with eight center pairs (u,v) and
their central reflections, mapped to (L−(4u−3v)/5,(3u+4v)/5) in
world coordinates. The exact list is in check.py. Call the result A
and put B=A+(4,4). The two boxes overlap on Q=[4,L]².

* Keep both tilted inventories, remove each component's eight uprights
  wholly inside Q, and fill [0,4]×[L,W] and [L,W]×[0,4] with sixteen
  uprights each. The nominal 32+84=116 would still need seven uprights
  in Q. In fact **two exterior pairs already overlap**, at lower-left
  coordinates (46/7,25/7) versus (7,4) and their transposes. Deleting
  (7,4) and (4,7) leaves a checked 114, not a hard 116.
* Even granting both exterior repairs elsewhere, seven fresh upright
  units wholly inside Q remain impossible if just **four** specific
  mutually compatible blockers are retained. The other units need not
  be fixed. This is not a bound for unrestricted orientations or
  assignments to other regions, or for all n123 packings.

## Four blockers suffice for the second failure

Hold A's tip at (u,v)=(53/10−4/21,79/35), its wing at
(43/10−4/21,137/70), the opposite tip under (x,y)→(W−x,W−y)
and the upright [7,8]×[5,6]. All are in the checked 114.
Each lower-left coordinate for an upright in Q belongs to
[4,4.89], (4.89,5.84), or [5.84,46/7]. Call these low, middle, high.
Every product cell holds at most one since its two spans are <1.

Low-low contains no feasible placement: all such units strictly contain
(4.92,4.92), inside the tip. High-high similarly strictly contains
(W−4.92,W−4.92), inside the opposite tip. Seven units therefore
require both middle-low and high-middle. A fixed vertex strictly
inside a new unit implies an interior overlap, even allowing tangency.

1. For middle-low the tip vertex (1163/210,174/35) forces x≥1163/210.
   The wing vertex (3233/525,723/175) then forces y≥723/175.
2. For high-middle the opposite tip vertex (41/6,6) forces y≤5.
   Every such unit overlaps the upright blocker vertically, so x≤6.
3. By cell order the second is above and right of the first, but the
   displacements are at most 97/210 and 152/175, both <1. Contradiction.

Thus six is an upper bound, not an asserted attainment. W is below the
S13 n123 scalar 11.591378145497709, but no 123 exists in this
registration and there is no verified gain. Reproduce in this directory:

    sha256sum -c checksums.txt
    python3 -B check.py | cmp - receipt.json

Only Python standard-library exact arithmetic; no optimizer or pose input.
