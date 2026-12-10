# Squares in Squares | Hopper Records: full notes of earlier versions

This file keeps, unchanged, the write-up of notebook version 43 (25 November 2026): the day-by-day history of v1 to v45, the analysis of the public
notebooks, the failed experiments and the full credits. The notebook itself shows a shorter text. Where a later correction exists it is in the notebook
(section "Corrections we owe").

# Squares in Squares: new public best + LP-hopper records, and what it takes to beat f = 1/2

**Certified score of this file: 22.0910393353** (official metric, after the float64 round trip the board applies) · **public LB: 22.0910393353**.
The best public notebook before this version is JoeGun's (jonathan1506) *#109 | Top 4.4% | 22.09113 | Fault DP, FQ, Stretch* of 25 November 13:00 (**22.0911274278**): a merge of the public files (mainly jazivxt's *Boxed In Sub* of 12:04, which carries v43 of this notebook) with its own steps, lower than any public file on n = 451, 694, 842, 901, 962, 932, 864 and 929.
This file is **8.81e-05 lower**, almost all of it from a new packing of n = 654, found by the hopper from n = 655 with one square missing (table below).

History of this notebook: v1 (LB 22.1070927) added de Winter's s(299); v2/v3 (LB 22.1070092) added s(305), s(367) and three more sizes;
v4 (LB 22.1066767) added 10 LP-hopper records on top of jazivxt's Boxed In. kmmmvs's merge has since taken those records, tightened their
certification margins and added n = 752; v5 (LB 22.1066621) started from that file and added 7 overnight hopper records.
Nevska's Explorer then merged v5 unchanged; v6 (LB 22.1065801) added 18 more overnight hopper records. jazivxt's Boxed In has since merged v6 and improved
19 sizes; v7 (LB 22.1063246) started from that file and the hopper, re-aimed at those sizes, improved several of them further.
prvsiyan's A Square Deal (and Areeb Ali's SiS, the same file) then merged v7 and polished 66 sizes; v8 (LB 22.1062247) started from that file and added 4 hopper records.
v10 (LB 22.1062062) started from Malyshev Danil's merge of v8 and added 9 hopper records. jazivxt's Boxed In then merged v10 and improved 17 sizes; this version (v11) starts from that file,
keeps kmmmvs's tighter margins where they are lower, and adds the records the hopper found when re-aimed at the sizes jazivxt had just improved; that was v11 (LB 22.1061949).
v12 (LB 22.1061947) started from kmmmvs's tightened copy of v11 and added n = 695; v13 (LB 22.1061692) added Ross Wade's new n = 367 and 969. The previous version (LB 22.1058543) started from prvsiyan's file of 23 November 06:40 and added the hopper records found since v13 (n = 367 re-optimised from jazivxt's new packing, 919, 646, ...). The version after it (LB 22.1058321) added alex chilton's n = 865 and the hopper's n = 864 and 867. The next version (LB 22.1058128) started from kmmmvs's tightened copy of that file and added the hopper's n = 990. jazivxt's Boxed In then merged that file and improved 16 sizes. The version after it (LB 22.1057992) started from jazivxt's file of 14:10 and added the hopper's further improvement of n = 336 and 646 and its n = 694. The next one (LB 22.1057913) started from mizeroluckygall's tightened copy of that file and added the hopper's n = 849, 973 and 990. Then jonathan1506 released 129 fresh layouts (0.013 better in total). The previous version (LB 22.0926343) started from sigmaborov's merge of that release with this notebook's records and added what the hopper found when aimed at jonathan1506's 129 new packings (n = 370 +2.6e-5, 740, 860, ...). asteriospanoras's Live Frontier Atlas then republished that file unchanged. The version after it (LB 22.0926335) added the hopper's n = 988, 646, 919 and 695. mizeroluckygall's Best Packing per n then merged that file with avazaku's tighter margins on 22 sizes. The previous version (LB 22.0926330) started from that file and added the hopper's n = 740, 695 and four more. prvsiyan's A Square Deal then polished 16 of this notebook's hopper records. The previous version (LB 22.0925908) merged that file, added the hopper's n = 451 and 805, and ran prvsiyan's polish on 23 more hopper records. asteriospanoras's Live Frontier Atlas then republished it unchanged. The previous version (LB 22.0925889) polished every size that the contact LP still found open (120 sizes). Ross Wade's Growing Packings then found new packings for n = 997, 962, 805 and 843; the version after it (LB 22.0925539) merged and polished them. asteriospanoras's Live Frontier Atlas then republished that file unchanged. The version after it (LB 22.0925537) polished the 44 sizes it still left open and added Malyshev Danil's n = 962 and the hopper's newest records. Malyshev Danil's Living Atlas then added alex chilton's n = 902, and Areeb Ali's Window Peel took n = 842 and 902 to the border-removal sides. The version after it (v35, LB 22.0925521 on its notebook run; not submitted) merged both, applied closure in both directions to every packing, and added new hopper records and a polish. v36 (LB 22.0922573) took jazivxt's new n = 695 and 694 of 24 November 10:21 and the hopper's jump from them. jazivxt, JoeGun and rishabhbafnaiiitd then added n = 264, 864 and 740 to v36; this version starts from those packings, adds the hopper's jumps at 740 and 864 and the n = 694 found from n = 695 minus one square. That was v37 (LB 22.0919947). JoeGun then published n = 585 and a tighter 740, which several notebooks merged with v37 within the hour; v38 (LB 22.0919131) merged them too and added n = 904. v39 (LB 22.0918146) added n = 992. v40 (LB 22.0917838) added the new n = 842, 901 and 962. v42 (LB 22.0916428; v41 was not published) added n = 992 again, JoeGun's n = 595 and the hopper's jump at JoeGun's n = 451. v43 (LB 22.0916418) polished what v42 changed. v44 (notebook version 42, certified 22.0912635, not submitted because JoeGun's #109 came out lower meanwhile) started from jazivxt's new packings of 25 November 11:48 and 12:04 and added what the hopper found from them. This version (v45) starts from JoeGun's #109 and adds n = 654 (table below).

The figures come first on purpose. In one line each:

1. **Gallery.** Twelve packings from this file. An orange frame marks a size this version changed.
2. **Before and after.** The sizes where this file beats the best public file, old and new side by side.
3. **The families the leaders still own.** Left: the side of n = k^2 + 1 and k^2 + 2. Until 23 November the public designs sat at f = 0.5208 and 0.5355 for every k >= 25; jonathan1506's release brings them to 0.508-0.513 and 0.517-0.525, below the single-block line, while the per-puzzle leaders still go below 1/2. The dashed line is the best a single 45-degree block in an upright grid can do (our analytic model, below). Middle: the public n = 677 design up to 22 November, rebuilt from that model and certified. Right: five sizes k^2 - c where this file still needs the full grid side k and a leader does not.
4. **Landscape.** The score of every puzzle (blue) against the plain grid (grey); green dots are puzzles where a team on the per-puzzle leaderboard is lower.
5. **Top public notebooks.** Each one's distance to this file and the idea it contributes.
6. **Gap map.** The fractional part f of L = k + f for every (k, d = n - k^2), and the distance to the per-puzzle leaderboard.
7. **Credits.** Whose layouts these are: the author whose file had each layout first, among the files we hold, and in orange the ones improved further here.

## What this version adds

**n = 654, from n = 655 with one square missing, the square chosen by compaction.** Until now the square to remove from a packing of n + 1 was picked at random near the tilted bands, and often removing it left the side where it was. Now each near-band square of the n + 1 packing is tried: remove it, then compact with the LP compactor of Ross Wade's `sq_engine`, no hopper, and keep the removals that shrink the side most. For n = 654 that means 295 removals (9 minutes); the best one (n = 655 minus square 44) compacts to 25.991274, 1.2e-3 above the side of the public file (25.990086), from 25.997198 for the unchanged n = 655. One hopper run of 600 s from there passed it: 25.989589 (1.9e-5 in score). From that packing, four more runs of 600 s with different seeds all reached 25.98798 to 25.98808, 5.9e-5 to 6.3e-5 further in score; five more from the best of them gained 2.2e-6 at most, and the contact polish (360 s) 3.3e-6, to 25.9878435. In total n = 654 is 2.2e-3 in side below the best public file (JoeGun's #109 has the same 25.990086 as before), 8.8e-5 in score.

Of the other sizes screened this way, the hopper (600 s each) from the compaction starts ended 6.3e-7 above our side at best for n = 685 (6 runs), 1.5e-4 for 234 (2 runs) and 1.1e-3 for 692 (3 runs).

**v44: the hopper on jazivxt's n = 842 (since overtaken).** jazivxt's Boxed In Sub of 25 November 12:04 took n = 842 from our 29.5078698 to 29.5050264. Six hopper runs of 600 s with different seeds, started from it, all improved it, the best to 29.5048054 (7.6e-6 in score), the contact polish (420 s and 360 s) took that to 29.5047231 (2.8e-6), and the border extension gave n = 901 and 962. JoeGun's #109 then published n = 842 at 29.5041136, 6.1e-4 in side below our packing, with n = 901 and 962 the same way; three hopper runs of 600 s from JoeGun's packing gained 2e-9 in score at most. n = 842, 901 and 962 here are JoeGun's, polished by 3.5e-9 in score.

**n = 540, 929 and 932.** jazivxt published these at 11:48 (1.8e-5, 1.6e-5 and 2.8e-5 in score below v43). Three hopper runs of 600 s on n = 540 gained 3.5e-7 to 3.9e-7, and the contact polish 2.5e-7 more, so n = 540 is 5.8e-8 lower in score than in JoeGun's #109, which had taken jazivxt's packing further. The same runs on 929 and 932 gained nothing above rounding; JoeGun's n = 932 and 929 are lower (5.5e-6 and 6.6e-7 in score), and one hopper run of 600 s from JoeGun's n = 932 plus the contact polish gained 3.2e-7.

**What did not work since v43.** The hopper's 48 runs of 600 s on 48 sizes that changed since version 24 of our submission file, and 17 more on the sizes changed most recently, gave nothing (n = 992 by 4e-9). A variant that also accepts uphill moves failed to recover known improvements in 8 runs of 600 s. 52 runs of 300 s from other layouts of the same size (at least 8 squares different from ours, in 40 of them at least 60; start side 1e-6 to 5e-4 above ours) gave nothing; eight runs of 600 s from the two nearest, n = 798 (six) and 850 (two), ended 6.4e-6 and 2.7e-5 above ours. For the one-square removals, we now compact the packing of n + 1 after removing each near-band square, before spending any hopper time: of the 29 sizes screened with a nonzero step, on nine (264, 401, 495, 591, 860, 907, 919, 968, 970) no removal moves the side at all; on three (685, 694, 234) compaction alone ends 3.5e-5, 2.4e-4 and 2.3e-4 above our side; the hopper runs from these starts are above (n = 694 has not been run yet).

**A polish of the sizes v42 changed (previous version).** prvsiyan's contact polish (`square_polish.py`, 420 s per size, eight processes) on the 20 sizes of v42 that changed in the last day: nine of them moved, 9.4e-7 in score together, n = 992 by 8.6e-7. Four hopper runs of 600 s from the polished n = 992 packing gained 1.1e-7 more; runs from n = 451 and 842 gained nothing.


**n = 451: the hopper's jump from JoeGun's packing.** JoeGun's #130 (25 November 04:19) published n = 451 at side 21.752857 (1.6e-5 below ours in score). Ross Wade's hopper, started from it with three seeds of 600 s, reached 21.752304 in one of them (2.6e-5 in score), and the contact polish took it to 21.752229, so n = 451 is 4.6e-5 lower than in v40. The same runs on JoeGun's n = 595 (5 seeds) gained nothing, so n = 595 is taken as published, 3.75e-5 lower than ours.

**n = 992: another jump.** Of 38 hopper runs of 600 s with different seeds on 17 sizes changed in the last day, only n = 992 gained more than rounding: one of its two seeds jumped from 31.911583 to 31.909896 (5.4e-5 in score). Seven further runs from that packing gained 5e-7 at most and the contact polish (400 s, twice) 4e-6, so n = 992 is 5.75e-5 lower in score than in v40.

**n = 842, 901 and 962: a new basin for JoeGun's k^2 + 1 design.** The farm's plain hopper, which tries the sizes changed most recently first, ran on n = 842 (29.5081786) for 300 s and jumped to 29.507977 (7.0e-6 in score); a second run added 2.4e-7, and eight runs of 600 s with different seeds ended between 29.507946 and 29.507967. n = 901 and 962 follow from n = 842 by border extension and the contact polish (prvsiyan's `square_polish.py`, 420 s per size, two loops with the closure between) took all three to 29.507870 + 0, 1 and 2: n = 842 is 3.1e-4 lower in side than in the previous version, 1.1e-5 in score, and n = 901 and 962 1.0e-5 each.


**n = 992, from n = 993 with one square missing (previous version).** We ran the start described below for 600 s on 16 sizes where the step from n to n + 1 is below 0.0065 in side, one removed square each, within two squares of a tilted one. One of the 16 passed the file: n = 992, from 31.914685 to 31.913938 (2.4e-5 in score). From there, eight hopper runs of 600 s: seven ended within 3e-5 of the start in side, and one jumped to 31.911849 (6.6e-5 in score); eight more from that one reached 31.911645 (6.5e-6), seven of 300 s added 1e-7 at most, and the contact polish (300 and 450 s) 2.0e-6, to 31.911583. In total n = 992 is 9.85e-5 lower in score. A second batch of seven starts on other sizes gave nothing.

**n = 904, from n = 905 with one square missing (previous version).** The start described below (remove one square, run the hopper from the hole) gave no win in 104 runs of 120 s on 18 sizes. We then ran the eight nearest misses for 600 s each, and one of them, n = 904, passed the file: 30.563087 to 30.563013. Six more hopper runs of 600 s from that packing, with different seeds, all ended at 30.562890, so the gain is 2.0e-4 in side and 6.5e-6 in score. JoeGun's new n = 585 and 740 gave the hopper little (6e-9 at 585 in five runs, nothing at 740 in three), and the contact polish 1.4e-9 for both, so they are in this file almost as published.

**Hopper on packings another notebook has just published (previous version).** This has produced the largest gains of this notebook, although not every time (JoeGun's n = 585 above gave almost nothing). Each time, the hopper starts from a packing that another notebook published within the last hours, and jumps to a new basin: n = 695 (2.1e-4 in score, from jazivxt's packing, 24 November), n = 740 (1.5e-4, from JoeGun's) and n = 864 (1.3e-5, from JoeGun's), next to n = 367 (1.5e-4, from jazivxt's, 23 November). The same runs on the unchanged layouts before gave far less (n = 695: at most 3.7e-6).

**A start with one square missing.** A packing of n + 1 squares whose side is close to the side of n can be a start for n: remove one square and run the hopper from the hole. From the n = 695 packing, 6 of 16 distinct removed squares (120 s each) improved the n = 694 of the file at that time, the best by 1.3e-3 in side (4.9e-5 in score); four of the 16 were run a second time and one of them won again. All six were within two squares of the tilted bands. On 14 other sizes 93 distinct random removals (102 runs) gave nothing, most of them far from the bands. A second campaign removed only squares within two of the bands: 104 starts on 18 sizes, 120 s each, against the improved file, gave no win, so closeness to the bands is not enough by itself; the eight nearest misses, run for 600 s, gave one, n = 904 (2.4e-6). In all, 42 runs of 600 s from such starts (the nearest misses, then near-band squares on sizes not run long before) gave two wins, n = 904 and n = 992. (The previous version of this text counted the four repeated runs as separate starts.)

**Also in the previous version: jazivxt's new n = 264** (4.2e-5 in score; published 24 November 12:32), and a contact polish of 694, 740, 864. 

**The largest single gain so far: n = 695.** jazivxt's Boxed In Sub of 10:21 published a new packing for n = 695 (side 26.829469, from 26.831345 before). Aiming the hopper at jazivxt's new sizes (600 s, several processes per size) took n = 695 to 26.823825 (2.1e-4 in score; four runs of 600 s ended between 26.823818 and 26.824037, and the last to save was kept), and the contact polish to 26.823784, equal to the per-puzzle leaderboard side we use (26.823784, snapshot of 20 November) to 6 digits. Earlier hopper runs on n = 695 from the older layouts gave at most 3.7e-6. For n = 694 the hopper and the polish gave 6.4e-7 in score over jazivxt's packing, for n = 992 2.9e-8. Closure from the new n = 695 does not improve any other size.


**Closure in both directions, over the whole file.** A packing of n squares with side L gives n + 2 floor(L) + 1 squares at side L + 1 (add an L-shaped border), and a packing whose last row and column are upright squares gives n - 2 floor(L - 1) - 1 squares at side L - 1 (remove it). We had applied this only to newly found records, not to the polished ones. Cutting every packing at its four corners, and removing every unit row and column that lies between two fault lines, gives n = 902 from 963 (7.3e-8 in score) and n = 842 from 901 (1.8e-8); polishing the new 902 gives another 1.4e-9, and its border gives 963 back, 1.4e-9 lower. We also ran the same transforms over every distinct packing (about 7,100) in the files we hold whose side is within 2e-3 of the best: apart from n = 962 by 1e-11, no valid packing improves anything. In the file itself, the other nine pairs (n, n + 2 floor(L) + 1) whose larger packing is better have no removable border, neither at a corner nor between fault lines.

Areeb Ali's *Window Peel* (09:18 and 09:47) has exactly these two closures under that name (n = 842 and 902, sides equal to ours to 1e-10 before our polish). Two more records of others are this closure, checked on their files: Malyshev Danil's n = 962 is this notebook's n = 901 plus an L-border (its corner box with 901 squares has side 30.5081890923, ours 30.5081890920), and alex chilton's n = 902 has side 30.5166578852, against 30.5166578611 for our n = 963 without its border.

**This version's search.** The hopper, aimed for 300 s each at the 26 layouts of JoeGun that the farm's range leaves out, won on n = 875 (5.0e-8), 842 and 962 (1.2e-8 and less). (n = 695 came on 24 November the same way, from a fresh packing of jazivxt: 2.1e-4, the largest win.) A contact polish of 38 sizes (the 37 still open after the merge and the new hopper packings, 240 s each) gained 7.6e-7 (n = 842 by 3.2e-7, 962 by 2.1e-7); the border extension of the polished n = 842 to 901 and 962 gained another 4.1e-7; a second loop of 400 s on eight sizes gained 2.5e-7.

**Contact polish (versions 29-32).** prvsiyan's contact LP found a first-order move in 122 of 999 sizes of the v29 file; its trust-region polish improved 120 of them (n = 901 by 1.0e-6 in score, 842 by 7.4e-7; the LP failed on n = 805 and 862). Ross Wade's four new packings of 24 November (n = 997, 962, 805, 843) were polished the same way: n = 997 by 7.1e-6 and n = 805 by 3.1e-6. A second pass over the v32 file polished 44 of the 46 sizes it left open, by 7.2e-8 in total (the LP failed on n = 862 and 969).

The hopper records come from Ross Wade's force-guided LP hopper. Up to 22 November we aimed it at the sizes where some team on the per-puzzle leaderboard was ahead by less than 4e-3 in side (a nearby basin more than a new design); since then it has run breadth-first over the two-band family (n from 401 to 1000 with fractional side 0.6 to 0.97, whatever the gap to the leaderboard, fewest runs first, 300 s each), plus runs re-aimed at sizes another notebook had just improved (6881 runs in all, on 386 different target sizes).
Against the best public file this version gives **9 certified improvements** (hopper, polish and closure together), 8.81e-05 in total (the largest: n = 654):

| n | best public file | this file | gain in score | how |
|---|---|---|---|---|
| 654 | 25.9900861902 | 25.9878435380 | 8.769e-05 | Ross Wade's hopper from n = 655 minus one square (start chosen by compaction), then contact polish |
| 932 | 30.9344742866 | 30.9344644772 | 3.213e-07 | jazivxt's packing of 25 Nov 11:48, polished by JoeGun (#109, 13:00), then Ross Wade's hopper and contact polish |
| 540 | 23.7502360160 | 23.7502346760 | 5.766e-08 | jazivxt's packing of 25 Nov 11:48 (Boxed In Sub), then Ross Wade's hopper and contact polish |
| 992 | 31.9097179894 | 31.9097178383 | 4.796e-09 | contact polish; earlier hopper packing tightened by jazivxt (25 Nov 11:48) |
| 842 | 29.5041135731 | 29.5041134688 | 3.595e-09 | contact polish of JoeGun's packing (#109, 25 Nov 13:00, after jazivxt's of 12:04) |
| 901 | 30.5041135731 | 30.5041134689 | 3.473e-09 | border of n = 842 (closure, as JoeGun), then contact polish |
| 962 | 31.5041135731 | 31.5041134689 | 3.361e-09 | border of n = 842 twice (closure, as JoeGun), then contact polish |
| 401 | 20.5329857868 | 20.5329857363 | 2.523e-09 | contact polish of an earlier hopper packing (JoeGun's layout) |
| 921 | 30.8118461466 | 30.8118461135 | 1.089e-09 | margin of jazivxt's packing (25 Nov 11:48) |

Rows marked *contact polish of existing layouts* are polished with prvsiyan's `square_polish.py` (A Square Deal, Apache 2.0): the layout is the author's named in the credits figure, the polish is run here, and it keeps a packing only if the official metric accepts it on the exact and the float64 route.

### Where the hopper wins (measured on about 1,500 runs)

Until 22 November all of its wins were at n > 400 with fractional side f between 0.6 and 0.97: the two-band layouts (two blocks of slightly tilted squares along two walls); 299 runs elsewhere gave none. Since then it has also won where others had just published a fresh layout: n = 367 (+1.5e-4, 23 November, on a packing jazivxt had just improved), 336 and 370, and on 24 November JoeGun's k^2 + 1 design at n = 842, 901 and 962 (f = 0.508) and n = 875 (f = 0.984), each by 5e-8 or less. Most of the gain arrives as rare jumps to a new basin (n = 858: +5.5e-5, 807: +4.8e-5, 750: +3.5e-5 over three runs).
We then compared three uses of the same CPU for one hour: breadth (300 s on two-band sizes the hopper had seen least) gave about 0.9e-6 score per process-hour; depth (900 s again on sizes that had already jumped) about 0.5e-6; Evan Daniel's `fq` basin hopping 0 (its quench never got back to the starting side). The search now runs breadth-first on the two-band family only.

Plus an analysis of where the remaining points are (figure 3 and below), with the code that rebuilds the public k^2 + 1 design from four numbers.

## Analysis of the top public notebooks

- **Nevska, Squares in Squares Explorer** (22.1066621). An explorer of the public frontier and the per-puzzle leaderboard; its merged submission is now this notebook's v5, size for size.
- **Sung Heo (kmmmvs), Public Merge Daily** (22.1066766). A daily certified merge of the public notebooks (it lists this notebook as a source). Since v4 it carries our 10 hopper records with their certification margins tightened from ~1e-11 to ~1e-13 (about 1e-10 each), and a new n = 752 (+1.05e-7).
- **jonathan1506 (JoeGun), #28 | Top 1.2% | 22.09266 | Fault DP, FQ, Stretch, 23 November** (22.0926624). Releases the packings where this rank-28 team leads the public best: 129 sizes, 0.013 in total, found with fault-line DP, `fq` quench and stretching; four of them match the Kaggle per-puzzle best.
- **JoeGun (jonathan1506), #109 | Top 4.4% | 22.09113 | Fault DP, FQ, Stretch, 25 November 13:00** (22.0911274). A merge of the public files (mainly jazivxt's of 12:04) with its own steps; it is lower than any public file on n = 451 (4.7e-5), 694 (2.2e-5), 842, 901, 962 (2.1e-5, 2.0e-5, 2.0e-5 below v44), 932 (5.5e-6), 929 (6.6e-7) and 864 (2.0e-7). This version starts from it.
- **Malyshev Danil, Living Atlas of Tight Packings, 25 November 12:17** (22.0912948). jazivxt's 12:04 file with the border extension of n = 842 at 901 and 962 (1.3e-6 in score).
- **jazivxt, Boxed In Sub, 25 November 11:48 and 12:04** (22.0915792 and 22.0912961). v43 with new packings for n = 932, 540, 929 (2.8e-5, 1.8e-5, 1.6e-5) and 992 (7.5e-7), then also 842, 901 and 962 (9.8e-5, 9.4e-5, 9.1e-5). The starts of this version. Its data file is its own dataset; the notebook only writes it out.
- **Sung Heo (kmmmvs), Squares Public Merge Daily 261124, 25 November 08:57** (22.0916417) and **Sargis Khachatryan (avazaku), Contact LP + Cusp Bounds, 25 November 07:34** (22.0916417). v43 with n = 992 tightened by 5.5e-8 and n = 843 by 7e-11 in score; kmmmvs also n = 401 by 5e-11.
- **mizeroluckygall, Best packing per n, 25 November 00:06** (22.0918146), **Sargis Khachatryan (avazaku), Contact LP + Cusp Bounds** (22.0918146443), **Sung Heo (kmmmvs), Squares Public Merge Daily 261124** (22.0918146444) and **asteriospanoras, Live Frontier Atlas** (22.0918146444). The previous version of this notebook with margins tightened by 3e-10 or less (the largest at n = 843, 2.3e-10 by mizeroluckygall; avazaku's at n = 698 is 4e-12). The figures above compare against mizeroluckygall's file.
- **Sargis Khachatryan (avazaku), Contact LP + Cusp Bounds, 24 November 21:25** (22.0919131), **Areeb Ali, Certified Union + Window Peel, 21:18** (22.0919131) and **mizeroluckygall, Best packing per n, 20:42** (22.0919131). The previous version of this notebook (v38); n = 843 is tightened by 1.5e-10 (avazaku) and 5e-11 (Areeb Ali) in score, and mizeroluckygall's file has no lower size.
- **asteriospanoras, Live Frontier Atlas, 24 November 20:42** (22.0919131). Its frontier file is the previous version of this notebook, byte for byte.
- **JoeGun (jonathan1506), #107 | Top 4.4% | 22.09192 | Fault DP, FQ, Stretch, 24 November 18:00** (22.0919197). The previous version of this notebook with a new n = 585 (7.3e-5 in score) and a tighter n = 740 (1.6e-6); this version takes both.
- **Areeb Ali, Certified Union + Window Peel, 18:20** (22.0919197), **sigmaborov, Certified Contact Polish** (22.0919197) and **mizeroluckygall, Best packing per n, 18:24** (22.0919197). The previous version of this notebook merged with JoeGun's two packings; none has a size more than 1e-10 below that merge.
- **JoeGun (jonathan1506), #107 | Top 4.4% | 22.09221, 24 November** (22.0922091) and **rishabhbafnaiiitd, Jammed Lattice Geometry, 14:03** (22.0922091, the same file to 1e-9). Our v36 with jazivxt's n = 264 and tighter n = 864 (6.6e-6) and 740 (6.4e-8), the starts of the hopper's jumps in v37. (rishabhbafnaiiitd's 12:26 output was our v36, unchanged.)
- **jazivxt, Boxed In Sub, 24 November 12:32** (22.0922157). Our v36 with a new n = 264 (4.2e-5), which this notebook takes as published.
- **jazivxt, Boxed In Sub, 24 November 10:21** (22.0924751). A merge that carries this notebook's v33 (and Areeb Ali's window peels) and has new packings for n = 695 and 694 (7.1e-5 and 7.4e-6 in score) and a slightly tighter n = 992. v36 started from its n = 695 and 694.
- **Areeb Ali, Certified Union + Window Peel (formerly SiS | How Tight Can 1,000 Packings Get?), 24 November 09:47** (22.0925536). Merges every attached packing, certifies, closes the set under deletion and L-strip extension, and peels windows out of larger packings (n = 842 from 901, n = 902 from 963). Not lower than this file on any size. The 09:18 run was the first to publish the two peels and tightened n = 638 and 970, which this version starts from.
- **prvsiyan, A Square Deal, 24 November 09:01** (22.0925538). A merge on an earlier base than this notebook's, with better n = 864 and 910 (2.6e-8 and 1.8e-8, long polish of packings from Malyshev Danil's Living Atlas); this version takes both.
- **Malyshev Danil, Living Atlas of Tight Packings, 24 November 08:16** (22.0925537). Carries the previous version of this notebook plus alex chilton's tighter n = 902 (7.2e-8), to 3e-10 in side.
- **Sargis Khachatryan (avazaku), Contact LP + Cusp Bounds, 24 November 08:18** (22.0925537). The previous version of this notebook with n = 862 tightened by 1e-9, which this version takes.
- **alex chilton, Fault-line DP + Basin Hopping, 24 November 06:23** (22.0925538). A tighter n = 902 (7.2e-8 below the previous version; it is n = 963 without its border row and column); higher than this notebook on the other sizes that differ.
- **asteriospanoras, Live Frontier Atlas, 24 November 06:23** (22.0925539). Its frontier file was this notebook's v32 file, unchanged.
- **Malyshev Danil, Living Atlas of Tight Packings, 24 November 05:11** (22.0925641). A certified merge with a CPU contact LP; it carries an earlier version of this notebook; its n = 962 (6.6e-8 below ours then) is this notebook's n = 901 plus an L-border, a step we had missed.
- **mizeroluckygall, Best packing per n, 24 November 04:19** (22.0925642). Merges Ross Wade's file with this notebook's v30; not lower than the previous version of this notebook on any size.
- **Ross Wade, Growing Packings: Shared Fractions and Bands, 24 November 02:27** (22.0925647). A merge that carries an earlier version of this notebook plus a live run of their force-guided LP hopper: new packings for n = 997 (2.4e-5), 962 (9.7e-7), 805 (7.8e-8) and 843 (1.1e-8). It did not carry this notebook's polish of 23 November (lower than it on 4 sizes, higher on 554).
- **asteriospanoras, Live Frontier Atlas, 24 November 03:07** (22.0925908). Its frontier file was this notebook's v29 file, unchanged.
- **mizeroluckygall, Best packing per n, 24 November 02:17** (22.0926038). Merges alex chilton's Fault-line DP file with the public notebooks (6.4e-6 below it); not lower than the previous version of this notebook on any size.
- **alex chilton, Fault-line DP + Basin Hopping, 24 November** (22.0926102). Carries an earlier version of this notebook; not lower than the previous version of this notebook on any size.
- **Sargis Khachatryan (avazaku), Contact LP + Cusp Bounds, 24 November 01:31** (22.0926271). prvsiyan's file of 00:56 with tighter certification margins on 30 sizes (9.7e-9 in total). On 17 sizes it was below this notebook's hopper + polish packings (5e-10 in total); this notebook takes those 17 packings from it.
- **prvsiyan, A Square Deal, 24 November 00:56** (22.0926271). Carries the previous version of this notebook and polishes 16 of its hopper records with a trust-region contact LP (`square_polish.py`): n = 370 by 4.3e-6, 740 by 1.2e-6, 646 by 2.0e-7. This version keeps those polished packings and uses the same polish on 23 more.
- **mizeroluckygall, Best packing per n, 23 November 23:40** (22.0926335). The previous version of this notebook merged with avazaku's tighter certification margins on 22 sizes (1.4e-09 in total).
- **Sargis Khachatryan (avazaku), Contact LP + Cusp Bounds, 23 November 22:11** (22.0926624). Starts from sigmaborov's file, scales centre moves by 1e-8 and solves a wall-slack LP per packing (then a small-rotation LP); against this notebook's previous version it tightens 22 sizes, by 1e-10 or less each.
- **asteriospanoras, Live Frontier Atlas, 23 November 22:32** (22.0926343). Rebuilds the public frontier several times a day and charts who moved it, size by size; its frontier file (dataset *Squares in Squares - Best Packings*) was this notebook's v25 file, unchanged.
- **sigmaborov, Certified Contact Polish, 23 November** (22.0926624). Merges jonathan1506's release with this notebook's records and polishes contacts (5e-9).
- **alex chilton, Fault-line DP + Basin Hopping, 23 November 20:10** (22.1057901). Carries an earlier version of this notebook and improves n = 336 (+1.2e-6).
- **prvsiyan, A Square Deal, 23 November 20:30** (22.1057909). Carries an earlier version of this notebook and improves n = 694 (+3.9e-7) with its contact polish; this version uses that packing.
- **prvsiyan, A Square Deal, 23 November 19:50** (22.1057913). The previous version of this notebook with a certified contact polish of n = 971, 686, 639 and 699 (1.9e-8 in total).
- **mizeroluckygall, Best packing per n, 23 November 17:20** (22.1057992). The previous version of this notebook with tighter certification margins on 3 sizes (3e-10 in total).
- **jazivxt, Boxed In Sub, 23 November 14:10** (22.1058051). Carries the previous published version of this notebook and improves 16 sizes, most of all n = 336 (+5.9e-6) and 919 (+1.0e-6).
- **alex chilton, Fault-line DP + Basin Hopping, 23 November 13:50** (22.1058128). Its output equals the previous version of this notebook to 1e-10 (same total, slightly looser margins on 11 sizes).
- **Sung Heo (kmmmvs), Public Merge Daily, 23 November 11:20** (22.1058321). The previous version of this notebook with tighter certification margins on 15 sizes (3.4e-9 in total).
- **alex chilton, Fault-line DP + Basin Hopping, 23 November** (22.1058641). Its output matches the v16 file in this notebook's attached dataset (published there before we could submit it) on every size except n = 865, which it improves by 3.6e-8.
- **prvsiyan, A Square Deal, 23 November 06:40** (22.1060601). A certified merge with contact polish: jazivxt's 04:20 file plus n = 641 (+1.3e-7).
- **jazivxt, Boxed In Sub, 23 November 04:20** (22.1060603). Carries this notebook's v13 and improves n = 367 (+6.3e-5), 698 (+3.5e-5) and 645 (+1.1e-5).
- **Sung Heo (kmmmvs), Public Merge Daily, 23 November 02:20** (22.1061692). This notebook's v13 with tighter certification margins on 5 sizes (1.4e-10 in total, no new layouts).
- **lucifer19, Think. Select. Reclose, 23 November 01:50** (22.1061692). A merge with closure and selection; its file is this notebook's v13 with n = 695 tightened by 1e-10.
- **Ross Wade, Growing Packings: Shared Fractions and Bands, 22 November 21:10** (22.1061806). Its 21:10 output improves n = 367 by 2.5e-5 and n = 969 by 3.5e-7 over the public merges; it does not yet carry their newest records.
- **Sung Heo (kmmmvs), Public Merge Daily, 22 November 19:10** (22.1061949). This notebook's v11 with tighter certification margins on 14 sizes (1.7e-9 in total, no new layouts).
- **jazivxt, Boxed In Sub, 22 November 16:50** (22.1061975). Merges this notebook's v10 and improves 17 sizes, most of all our hopper records n = 695 and 750 (+2.6e-6 and +2.5e-6) and n = 645 (+2.3e-6).
- **Malyshev Danil, Living Atlas of Tight Packings** (22.1062153). A certified merge with contact LP; on 22 November it carries this notebook's v8 and improves n = 919 (+4.8e-7), 807, 866 and 927.
- **prvsiyan, A Square Deal** (22.1062728) and **Areeb Ali, SiS | How Tight Can 1,000 Packings Get?** (22.1062728). Certified merges with contact polish; on 22 November they carry this notebook's v7 (through Malyshev Danil's Living Atlas) and improve 66 sizes, n = 750 by 4.9e-5 and the rest by 1e-6 or less.
- **jazivxt, Boxed In Sub, 22 November** (22.1063468). Merges this notebook's v6 and improves 19 sizes: n = 547 (+1.2e-4), 750 (+5.1e-5), 653 (+4.6e-5), and tighter versions of several of our hopper sizes.
- **jazivxt, Boxed In, 21 November** (22.1066820). A dataset of crowdsourced packings plus a "Visual Optimizer" (soft-to-rigid physics, fault forces, donor recombination of rectangle pieces). Its new packings since 20 November are two-band layouts: two blocks of slightly tilted squares (about 15 degrees) along two walls, the rest an upright grid. They took 26 sizes between n = 807 and 995 by up to 9e-5 each. It also carries this notebook's v3 records (n = 299, 305, 367).
- **sigmaborov, Certified Contact Polish** (22.1066820). An exact contact polish of Boxed In: 8 sizes, 9e-10 in total. After it, every packing in the bank has its closest pair within 1e-11 of touching, so there is nothing left for margin polish.
- **alex chilton, Fault-line DP**: Chris Deotte's composition. The public k^2 + 1 and k^2 + 2 designs are exactly such compositions (a 45-degree block where two grid continents meet).

## Where the rest of the gap is

The per-puzzle leaderboard is ahead on 369 sizes by 0.060 in total. Two families are large, structured and easy to read:

- **n = k^2 + 1, k^2 + 2.** We wrote an analytic model of the public design: an a x b block tilted by theta, rows of upright squares split by it, each row with its own vertical offset chosen by dynamic programming, and c full columns. It reproduces the public side for n = 677 up to 22 November exactly (26.520815, certified). Counting the waste gives a clean bound for one 45-degree block: every row it crosses wastes exactly 1 (two half-unit triangles), while the slack strip it fills gains f per crossed row, so f >= 1/2 + 1/(2D), where D = m sqrt(2) is the number of crossed rows. For the 17 x 17 block that is 0.520815: the public value. Scanning every 45-degree block size with 0-3 full columns for k = 19-31 and d = 1-4 (52 (k, d) pairs), and ranking 6744 block / column choices with the row-offset DP for k = 27, 29, 31, found nothing below it. So anything below 0.5208 needs a different mechanism, not a better-placed block: jonathan1506's designs of 23 November (f = 0.5082 for k^2 + 1 at k = 29-31) are such designs, and the per-puzzle leaders go further still (0.4895 at k = 31).
- **n = k^2 - c at the threshold** (605, 762, 819, 877, 1000). One square more than the last size the public two-band layout can pack below k. Inserting a square into the n - 1 layout and squeezing stops above k (n = 762: 28.0087).

## Credits and thanks

This file stands on other people's work. Thank you to everyone who shares packings and code openly.

**Layouts by first appearance** (the author whose file had the layout first, among the 338 files we hold, ordered by file time; a layout counts as the same when the sides agree to 2e-6, plus the few that were polished further than that, traced by hand): cdeotte 148, jazivxt 126, JoeGun (jonathan1506) 112, penguin069 48, this notebook (Ross Wade's hopper, from others' layouts) 20, saamhm 16, Sargis Khachatryan (avazaku) 12, mdmuqtadirfuad 10, Sung Heo (kmmmvs) 9, prvsiyan 9, Areeb Ali 7, tomkodaj 5, Ross Wade 5, alex chilton 5, Malyshev Danil 5, lianlian99 4, mufasasimon 3, nilanjansaha123 2, Joost de Winter 2, kirilltym 2, nevska 2, lucifer19 1, octaviograu 1, kazuhiroyogo 1, amirhezekiahespanto 1, rishabhbafnaiiitd 1, az05192000gmailcom 1; 442 sizes are plain grids. Earlier versions of these files that we did not download cannot be seen this way, so an author can be listed for a layout that first appeared elsewhere.

**Correction (25 November).** In versions 39 to 41 the credits chart counted n = 842, 901 and 962 (versions 40 and 41 also n = 451) as this notebook's layouts; the designs are JoeGun's, and only the hopper's jump and the polish are ours. They are back with JoeGun, as improved here, and the bar of the hopper's jumps now says that they start from other authors' layouts. The line on avazaku's notebook in the top-notebooks figure of version 41 gave a rate ("1.1e-7 in 23 hours") that we had no data for.

**Correction (24 November).** The credits chart in versions 26 to 32 of this notebook was wrong. It credited more than 400 sizes each to JoeGun and to sigmaborov only because their large merges came first in our ordering: of the sizes it showed for them in version 32, JoeGun's 442 are plain grids and sigmaborov's 406 all had the same side in an earlier file. It also showed layouts of others, most of them JoeGun's, as this notebook's when we had only polished them. The chart above replaces it. Version 32 also said that the second polish pass failed on n = 805 and 862; it was 862 and 969.

- **jonathan1506 (JoeGun)**, [#28 | Top 1.2% | 22.09266 | Fault DP, FQ, Stretch](https://www.kaggle.com/code/jonathan1506/28-top-1-2-22-09266-fault-dp-fq-stretch) and the dataset [JoeGun Squares in Squares Packings](https://www.kaggle.com/datasets/jonathan1506/joegun-squares-packings): 129 fresh layouts, released for others to merge; 112 of the layouts in this file appeared first there. Its n = 864 and 740 packings of 24 November were the start of v37's two hopper jumps, and its n = 585 and 740 of 18:00 are in this version. Thank you for sharing them.
- **sigmaborov**, [Certified Contact Polish](https://www.kaggle.com/code/sigmaborov/squares-in-squares-certified-contact-polish): the merged and polished base of v25.
- **prvsiyan**, [A Square Deal | Research to Verified Packings](https://www.kaggle.com/code/prvsiyan/a-square-deal-research-to-verified-packings) (Apache 2.0): its 24 November 00:56 merge (16 of our hopper records, polished) and its trust-region contact polish `square_polish.py` (with `float_gate.py`), which we ran (code unchanged, with a longer LP time limit in later rounds) on 23 more of our hopper records, on 120 sizes of the v29 file, on Ross Wade's four new packings and on 44 sizes of the v32 file. Thank you for publishing the polish code.
- **mizeroluckygall**, [Best Packing per n](https://www.kaggle.com/code/mizeroluckygall/squares-in-squares-best-packing-per-n-lb-22-09): the merge the version before last started from.
- **Sargis Khachatryan (avazaku)**, [Contact LP + Cusp Bounds](https://www.kaggle.com/code/avazaku/contact-lp-cusp-bounds): the tighter certification margins of 22 sizes (wall-slack LP). Thank you for the careful LP.
- **asteriospanoras**, [Squares in Squares - Live Frontier Atlas](https://www.kaggle.com/code/asteriospanoras/squares-in-squares-live-frontier-atlas): the frontier tracker (its file was our v29, so no packing here is taken from it). Thank you for keeping the frontier charted.
- **Areeb Ali**, [Certified Union + Window Peel](https://www.kaggle.com/code/areebbb/squares-in-squares-certified-union-window-peel): published the two window peels (n = 842, 902) before us, and the tighter n = 638 and 970 this version starts from.
- **Malyshev Danil**, [Squares in Squares Living Atlas of Tight Packings](https://www.kaggle.com/code/malyshevdanil/squares-in-squares-living-atlas-of-tight-packings): the base of v10 (the 22 November merge, including the improvements at n = 919, 807, 866, 927), and n = 962 of 24 November (our n = 901 plus a border, published there first).
- **prvsiyan**, [A Square Deal | Research to Verified Packings](https://www.kaggle.com/code/prvsiyan/a-square-deal-research-to-verified-packings) (Apache 2.0), and **Areeb Ali**, [SiS | How Tight Can 1,000 Packings Get?](https://www.kaggle.com/code/areebbb/sis-how-tight-can-1-000-packings-get): the base of v8, including their polish of 66 sizes (n = 750 most).
- **Sung Heo (kmmmvs)**, [Fork of Squares Public Merge Daily](https://www.kaggle.com/code/kmmmvs/fork-of-squares-public-merge-daily-92ce4f) (Apache 2.0): the base of this version (its 22 November 19:10 output, our v11 with tightened margins) and of v5.
- **jazivxt**, [Boxed In](https://www.kaggle.com/datasets/jazivxt/boxed-in) dataset and [Boxed In Sub](https://www.kaggle.com/code/jazivxt/boxed-in-sub) (Apache 2.0): the base of v11 (22 November 16:50 output, including its improvements at n = 695, 750, 645 and more), itself a merge that credits the public notebooks and outside records it collects. Its new n = 695 and 694 (24 November 10:21) started the previous version's largest jump, and its n = 264 (12:32) is taken as published.
- **sigmaborov**, [Certified Contact Polish](https://www.kaggle.com/code/sigmaborov/squares-in-squares-certified-contact-polish): the polished versions of 8 sizes.
- **Ross Wade**, [Growing Packings Code and Data](https://www.kaggle.com/datasets/rosswade/growing-packings-code-and-data) (CC BY 4.0): the `sq_engine` force-guided LP hopper that found this notebook's records (we chose the targets and ran it; the engine is theirs), their n = 367 and 969 of 22 November, and their new packings for n = 997, 962, 805 and 843 of 24 November, which this version polishes ([Growing Packings](https://www.kaggle.com/code/rosswade/growing-packings-shared-fractions-and-bands)).
- **Joost de Winter** for s(299) and s(305), **Joshua Levy, the squares project** ([github.com/jlevy/squares](https://github.com/jlevy/squares), CC BY 4.0), and **romywicaksono** ([squares-pipeline](https://www.kaggle.com/datasets/romywicaksono/squares-pipeline), s(367)): the records this notebook added in v1-v3, now also in Boxed In.
- **Evan Daniel** ([evand/square-packing](https://github.com/evand/square-packing), MIT) for the `fq` engine; **alex chilton** ([starter kit](https://www.kaggle.com/datasets/alexchilton/squares-in-squares-starter-kit), Apache 2.0) for the fault-line DP code, the float64 lesson and n = 865 in this version; **Chris Deotte** for the fault-line composition.
- **inversion** (Kaggle), the [per-puzzle leaderboard](https://www.kaggle.com/code/inversion/squares-in-squares-per-puzzle-leaderboard), read through **Nevska**'s [Squares in Squares Explorer](https://www.kaggle.com/code/nevska/squares-in-squares-explorer) export (Apache 2.0). It decides where we search.
- Kaggle's metric notebook (`official_metric.py` is an unchanged copy, used only to certify).

## How the file is built

1. **Harvest.** mizeroluckygall's Best packing per n (25 November 00:06), avazaku's Contact LP + Cusp Bounds and kmmmvs's Public Merge Daily of that night, avazaku's Contact LP + Cusp Bounds (24 November 21:25), Areeb Ali's Window Peel (21:18 and 18:20), asteriospanoras's Live Frontier Atlas (20:42), sigmaborov's Certified Contact Polish, mizeroluckygall's Best packing per n (18:24), JoeGun's #107 (18:00 and early afternoon), rishabhbafnaiiitd's Jammed Lattice Geometry (12:26 and 14:03), jazivxt's Boxed In Sub (12:32 and 10:21), Areeb Ali's SiS / Window Peel (09:18 and 09:47), prvsiyan's A Square Deal (09:01), Malyshev Danil's Living Atlas (08:16), avazaku's Contact LP + Cusp Bounds (08:18), alex chilton's Fault-line DP (06:23 run), asteriospanoras's Live Frontier Atlas (06:23), Malyshev Danil's Living Atlas (05:11), mizeroluckygall's Best packing per n (04:19), Ross Wade's Growing Packings (02:27), lucifer19's Think. Select. Reclose (02:43), asteriospanoras's Live Frontier Atlas (03:07), evgendvorkin's Deep EDA (03:18), mizeroluckygall's Best packing per n (02:17), alex chilton's Fault-line DP (24 November), avazaku's Contact LP + Cusp Bounds (01:31), prvsiyan's A Square Deal (00:56), kmmmvs's Public Merge Daily (23 November 23:17), mizeroluckygall's Best packing per n (23 November 23:40), avazaku's Contact LP + Cusp Bounds (22:11), asteriospanoras's Live Frontier Atlas frontier file (22:32), jonathan1506's release and sigmaborov's and mizeroluckygall's merges of it (23 November evening), alex chilton's Fault-line DP (20:10, all its output files), prvsiyan's A Square Deal (20:30), kmmmvs's Public Merge Daily (19:50), mizeroluckygall's Best packing per n (17:20), jazivxt's Boxed In Sub (14:10), alex chilton's Fault-line DP (13:50), kmmmvs's Public Merge Daily (11:20), alex chilton's Fault-line DP (23 November), prvsiyan's A Square Deal (06:40), jazivxt's Boxed In Sub (04:20), kmmmvs's Public Merge Daily and alex chilton's Fault-line DP (02:20), lucifer19's Think. Select. Reclose (01:50), Ross Wade's Growing Packings (22 November 21:10), kmmmvs's Public Merge Daily (19:10), jazivxt's Boxed In Sub (16:50) and Malyshev Danil's Living Atlas (17:20) outputs of 22 November, Malyshev Danil's Living Atlas output of 22 November 13:10, prvsiyan's A Square Deal, Areeb Ali's SiS and alex chilton's Fault-line DP outputs of 22 November 08:35, jazivxt's Boxed In (notebook and dataset), Malyshev Danil's Living Atlas, Nevska's Explorer and kmmmvs's Public Merge Daily outputs of 22 November, every public notebook output on the Code tab updated on 21 November, the Boxed In dataset (all four submission files and its donor pieces), kmmmvs's private-packings bank, the jlevy/squares register (2,023 rational certificates) and open issues. Nothing beyond those merges (and this notebook's v5) was lower on any size.
2. **Certify like the board.** For each n the smallest-L candidate is written as float64 `repr` text and passed to the official metric; if it fails, the next one is tried.
3. **Close.** Deletion (s(n) <= s(n + 1)) and the L-border (n + 2 floor(L) + 1 squares in side L + 1) are applied to every new packing. The bank is closed: nothing moves.
4. **Search where the leaderboard says a better packing exists nearby.** Ross Wade's hopper on the sizes whose leaderboard gap is below 4e-3; every win is re-checked with our separating-axis test and the official metric, contacts opened by 2e-12.

## What we tried that did not move the score

| Idea | Result |
|---|---|
| Fault-line DP with Boxed In's rectangle gadgets added as donors (711 donors, 13587 gadgets) | 0 sizes improved |
| Single 45-degree block designs for k^2 + d, d = 1-4 (analytic model, 6744 ranked block / column choices) | best is the public 17 x 17 block; bound f >= 1/2 + 1/(2D) |
| Moving Boxed In's new two-band layouts to n +- 1 (insert a square, or delete one and squeeze) | 26 transfers, 0 below the current side |
| Threshold sizes k^2 - c: insert one square into the n - 1 layout, then squeeze | stops above k (762: 28.0087 vs leader 27.9955) |
| Margin polish | the closest pair is already within 1e-11 of touching on every size |
| `fq` basin hopping (Evan Daniel's quench, kicks, Metropolis on the side) on 6 two-band sizes, 15 min each | 0 improvements; never returned to the starting side |
| Deep hopper reruns (900 s) on sizes that had already jumped | 2 small wins in 8 runs; half the gain per CPU hour of breadth-first runs |


# Notes of v46 and v47 (26 November, moved out of the notebook)

**Wider moves (v47).** Where the plain hopper stopped, a variant of it was run: half of the trials pick up to 18 squares (the original allows 9) with a longer reach and insert more room (up to 0.28). On eight sizes where earlier runs of the plain hopper had stopped (600 s, one seed each: 642, 603, 995, 904, 585, 451, 540, 654) it improved one, **n = 654**: 25.9877282 to 25.9876800 (1.9e-6 in score), and three further runs from there added 1.7e-8 at most; the contact polish took it to 25.9876760 (1.4e-7). On 692, 694, 842 and 992 it gave nothing; on 932, 929, 864 and 843 it gave 4.4e-8, 1.4e-8, 2.2e-8 and 2e-9. Three runs on 500, 491 and 508 gave nothing.

**v46.** The hopper started from jazivxt's 25 November 16:06 packings: n = 692 went from 26.7907888 to 26.7887165 (7.9e-5 in score, four rounds of 600 s with two polishes in between) and n = 694 gained 1.1e-5; n = 642, 603 and 995 gave nothing.


# Notes of v48 and v49 (27 November, moved out of the notebook)

**n = 816, from n = 817 minus one square (v49).** The search loop screens delete-one starts all the time; for n = 816 the start that compacts to 28.98352 (5.8e-3 above our 28.977707) was improved by one 300 s hopper run to 28.977017 (2.4e-5 in score). Eight further hopper runs from there did nothing (thousands of promising local moves, none of which compacted); the contact polish then gave 6.5e-6, eight runs from the polished packing all gave 2.9e-6, and a second polish 7e-8, to 28.976746. In total 3.4e-5 in score. Closure (n = 873 and down) gives nothing.

**n = 603 and 508 (v48).** The search loop's hopper (600 s, new seeds) moved n = 603 and 508 by 6.6e-9 and 1.4e-8 in score; the contact polish then found 6.5e-7 and 7.9e-8 more, because the new basins were not yet tight. From the polished n = 603, two runs of the hopper and two of a wider one all jumped again (1.1e-6 in score), five more from there gave nothing, and a second polish took it to 24.9816488 (1.7e-8). In total n = 603 is 1.8e-6 lower in score than in v47.


# Notes of v50 (27 November, moved out of the notebook)

**n = 545 (v50).** jazivxt's Boxed In Sub of 27 November 05:24 published n = 545 at 23.821167 (1.7e-4 in score below v49). Two runs of the plain hopper (600 s) gave 5e-7 and the contact polish 9e-9; of four further runs, the one with wider moves (half of its trials move up to 18 squares) jumped to 23.820050 (4.7e-5). The polish gave 6.7e-6 more (six hopper runs from the same packing gave 1.5e-6 to 3.2e-6). From the polished packing, seven of eight runs gained about 5e-7, and one wider-move run jumped to 23.812775 (3.0e-4 in score); a last polish took it to 23.812764109, which is the per-puzzle leaderboard side we hold for n = 545 (Nevska, 20 November) to 9 digits. In total n = 545 is 3.6e-4 below jazivxt's packing in score. n = 694 gained 2.7e-7 the same way; 862, 410, 809, 875 and 927 gave nothing above 3e-9.


# Notes of v50 summary (28 November, moved out of the notebook)

**n = 545 (v50).** From jazivxt's packing of 27 November, the wider-move hopper jumped twice (4.7e-5, then 3.0e-4 in score) and the polish took it to 23.812764109, the per-puzzle leaderboard side we hold for n = 545 (Nevska, 20 November) to 9 digits; JoeGun's #129 has since merged it.

# Notes of v53 (28 November, moved out of the notebook)

**n = 491 (v53).** The search loop screens delete-one starts (remove one square of n + 1, compact) and now runs the wider-move hopper from the best of them. For n = 491 the start "n = 492 minus square 349" compacts to 22.68781, 3.7e-3 above our side; one 300 s run took it to 22.679861, 4.3e-3 below it (1.9e-4 in score). The contact polish added 2.0e-6 (seven hopper runs from the same packing gave 0.8e-6 to 1.7e-6). n = 491 had one of the largest gaps to the per-puzzle leaderboard in this file; it is still 0.018 in side above the leader (22.661648, 20 November).

# Notes of v54 (28 November, moved out of the notebook)

**n = 491 again (v54).** jazivxt tightened v53's n = 491 by 4.5e-5; all seven hopper runs of 600 s from their packing jumped further, and the best one, polished, is 22.676803 (9.1e-5 below their packing in score, still 0.015 in side above the per-puzzle leader).

# Notes of v55 (28 November, moved out of the notebook)

**Contact polish of the newest rows (v55).** No hopper win since v54. Two or three rounds of prvsiyan's contact polish on the 17 rows jazivxt tightened on 28 November and on 28 rows from JoeGun's files of 27 November moved 20 sizes (most: n = 910, 698, 868), 3.4e-8 in total: a small step that anyone can repeat with the polish code. Seven wider-move hopper runs of 600 s from the polished n = 910 and 698 found nothing.

# Notes of v57 (28 November, moved out of the notebook)

**More polish (v57).** asteriospanoras and mizeroluckygall listed v56 unchanged, and an equal score is listed above us. Two more rounds of prvsiyan's contact polish moved n = 698 by 1.1e-8 in score, 692 by 9.2e-9 and 540 by 1.0e-9 (2.1e-8 in all). Seven wider-move hopper runs of 600 s from the polished packings found nothing.

# Notes of v56 (28 November, moved out of the notebook)

**n = 692 (v56).** JoeGun's #152 of 28 November improved nine sizes of v55, among them n = 692 (26.7884008, 1.2e-5 in score). A wider-move hopper run of 600 s from it went to 26.7883166 (3.2e-6); two contact polish rounds took it to 26.7882952 (4.0e-6 in all). Five more hopper runs from there, and runs on 694, 866, 923, 991, 754 and 593, found nothing.

# Notes of v58 (28 November, moved out of the notebook)

**jazivxt's n = 694 and 927 (v58).** jazivxt's Boxed In Sub of 28 November (18:25 KST) added a new n = 694 (5.5e-5 in score) and n = 927 (3.0e-5) to v57 and tightened our n = 692 by 1.5e-6. Seven wider-move hopper runs of 600 s on 694, 927 and 692 found nothing; two to four rounds of contact polish moved 754 by 1.1e-8, 927 by 1.0e-8 and 694 by 2e-10, 2.1e-8 in all.

# Notes of v59 (28 November, moved out of the notebook)

**n = 593 from the search loop (v59).** The loop's wider-move hopper started from JoeGun's n = 593 of 28 November (24.8230204), and one run of 600 s jumped to 24.8226499 (1.5e-5 in score). The contact polish took it to 24.8224470 (another 8.3e-6); seven more hopper runs and a third polish found nothing more. In all 2.4e-5, the largest step since v54; n = 593 is still 0.007 in side above the per-puzzle leader.

# Notes of v60 (29 November, moved out of the notebook)

**n = 694 again (v60).** jazivxt's Boxed In Sub of 29 November (04:23 KST) tightened v59's n = 694 by 1.9e-6, to 26.8167482. A contact polish took it to 26.8167467; two of four wider-move hopper runs of 600 s from there jumped to 26.81658 (6.4e-6), and the polish of the better one gave 26.8165410 (another 1.4e-6). Seven more runs found nothing. In all 7.9e-6, plus 1e-8 from polishing 754, 991 and 698.

# Notes of v61 (29 November, moved out of the notebook)

**n = 410 (v61).** samanyu1808's sis-submit v2 of 29 November (09:24 KST) tightened v60's n = 410 by 4.1e-6, to 20.7629463 (the packing came from this notebook's wider-move hopper on jazivxt's n = 410 of 27 November). The contact polish took it to 20.7628982 (another 2.4e-6); seven wider-move hopper runs of 600 s and a second polish found nothing more. Their file also stores 556 other sizes with slightly looser margins (1.8e-8 in all; the table counts only the 50 where the side differs by more than 1e-9).

# Notes of v63 (29 November, built but not submitted)

**n = 973 from the search loop (v63).** The loop's wider-move hopper moved JoeGun's n = 973 (#140) from 31.66784049 to 31.66783995 (1.7e-8 in score); the polish gave 1.0e-8 more, six of seven further hopper runs moved it by 5.6e-9 to 9.0e-9 (the best was kept), and a last polish gave 5.5e-9: 31.66783918, 4.2e-8 in all. A small step, but a search result, not a margin.

# Notes of v62 (29 November, moved out of the notebook)

**n = 593 again (v62).** JoeGun's #140 of 29 November improved 38 sizes of v61 by 3.2e-4 in all, n = 593 most (24.8197933, 1.1e-4). From that packing one wider-move hopper run of 600 s went to 24.8176388 (8.85e-5 in score), and the polish to 24.8175575 (another 3.3e-6); three more runs found nothing. Of ten other new sizes tried with the hopper only n = 595 moved (3.4e-7). Contact polish of the 38 new packings added 1.3e-6 (n = 577 1.0e-6). n = 593 is still 0.0021 in side above the per-puzzle leader.

# Notes of v64 (29 November, moved out of the notebook)

**n = 817 (v64).** JoeGun's #134 of 29 November improved 13 sizes of v62 by 2.3e-4 in all (983 9.2e-5, 817 7.1e-5, 746 4.4e-5, 936 1.2e-5 ...). One wider-move hopper run of 600 s from their n = 817 (28.9840916) went to 28.9838904 (7.0e-6 in score), and four of five more runs went a little further, the best to 28.9838874 (another 1.0e-7). n = 746 moved by 1.6e-7; 983, 936, 626, 842 and 871 did not move. v63 (n = 973 from the search loop, 4.2e-8) was built but not submitted because #134 came out while it ran; its n = 973 is in this file.

# Notes of v65 (29 November, moved out of the notebook)

**n = 817 again (v65).** avazaku's Contact Residual Search took v64's n = 817 3e-9 further with its residual LP. From there all seven wider-move hopper runs of 600 s moved it again (1.8e-8 to 2.9e-8 in score), and from the best one six of seven more runs (8.5e-9 at most): 28.9838862, 3.8e-8 below avazaku's file. The contact polish stops on this packing (HiGHS gives no status), so only the hopper moved it.

# Notes of v66 (30 November, moved out of the notebook)

**n = 817 and 995 (v66).** prvsiyan's A Square Deal listed v65 with margins 2.6e-10 tighter. Two more rounds of the wider-move hopper moved n = 817 by 6.2e-9 in score (now 28.9838861, 7.2e-6 below JoeGun's packing in score), and the search loop's hopper with two polish rounds moved n = 995 by 4.3e-9. In all 1.0e-8 below prvsiyan's file: a small step, at our own 1e-8 threshold for a new version.

# Notes of v67 (30 November, moved out of the notebook)

**n = 817, 965 and 973 (v67).** avazaku's Contact Residual Search moved v66's n = 817 by 8.9e-8. From that packing all three wider-move hopper runs of 600 s jumped by 2.2e-6 to 2.3e-6 in score (28.9838184), and six of seven more runs went a little further (28.9838177). The search loop had moved n = 965 by 5.1e-8 and 973 by 3.6e-9; the contact polish then took 965 a further 2.1e-7 and 973 1.4e-8. In all 2.6e-6 below avazaku's file.

# Notes of v68 (30 November, moved out of the notebook)

**n = 694 (v68).** JoeGun's #172 of 30 November added a new n = 694 to v67 (26.8157988, 2.3e-5 in score). All seven wider-move hopper runs of 600 s from it went to between 26.8154123 and 26.8154183 (1.44e-5 to 1.47e-5); the polish of the best one gave 26.8153807 (another 1.2e-6). Seven more runs from there found nothing. In all 1.6e-5 below JoeGun's file.

# Notes of v69 (30 November, moved out of the notebook)

**n = 874 (v69).** Malyshev Danil's Living Atlas of 30 November listed a new n = 874 (29.9709936, 1.7e-5 below v68) and smaller gains on 546, 654, 380, 508 and 988, but not v68's n = 694. The contact polish took their n = 874 to 29.9708185 (5.9e-6 in score) and the other five 3e-7 further; seven hopper runs on 874, 546, 654 and 380 found almost nothing (546: 4e-9). With v68's n = 694 this file is 2.2e-5 below theirs.

# Notes of v70 (30 November, moved out of the notebook)

**n = 927 from the search loop (v70).** One of the loop's wider-move hopper runs moved n = 927 (JoeGun's packing of #140, polished here in v62) from 30.8801292 to 30.8799578 (5.6e-6 in score); two polish rounds took it to 30.8798994 (another 1.9e-6). Seven more hopper runs from there found nothing. avazaku's Contact Residual Search had moved v69's n = 817 by 8.7e-9; seven runs from their packing gave 2.8e-9 more. In all 7.6e-6 below avazaku's file.

# Notes of v71 (30 November, moved out of the notebook)

**n = 694 again (v71).** JoeGun's #180 of 30 November tightened v68's n = 694 by 1.1e-6 (26.8153526). The contact polish took it to 26.8153148 (1.4e-6 in score); seven wider-move hopper runs added 1.1e-9. avazaku's Contact Residual Search then combined v70 with JoeGun's n = 694 and moved n = 817 by 8.9e-9; this file is 1.4e-6 below it.

# Notes of v72 (1 December, moved out of the notebook)

**Built on samanyu1808's new packings (v72).** samanyu1808's new bank submit of 1 December brought ten better packings, 7.1e-4 in all (904 3.7e-4, 577 1.3e-4, 843 5.5e-5, 921 4.3e-5, 785 4.0e-5, 627 3.3e-5, 642 3.2e-5 ...). One wider-move hopper run of 600 s on each of the seven largest moved three of them: n = 921 by 2.6e-5, 642 by 1.3e-5 and 577 by 6.1e-6. The contact polish added 1.1e-6 on their packings (843 6.0e-7, 785 2.6e-7, 627 1.6e-7) and 1.3e-6 on the three hopper results; seven more runs found nothing. These 4.7e-5 are small steps on top of their packings: thank you, samanyu1808, for sharing them.

# Notes of v73 (1 December, moved out of the notebook)

**n = 785 and 843 (v73).** Seven more wider-move hopper runs of 600 s on the samanyu1808 packings that v72 had not moved (904, 843, 785, 627, 759) found two: n = 785 went from 28.5114980 to 28.5102526 (4.4e-5 in score) and 843 by 1.1e-7. The contact polish took 785 to 28.5102023 (another 1.8e-6) and 843 a further 1.2e-7; seven more runs from there found nothing. In all 4.65e-5 below v72.

# Notes of v74 (1 December, moved out of the notebook)

**Built on samanyu1808's sis-submit v2 (v74).** samanyu1808's sis-submit v2 of 1 December brought a new n = 422 (4.7e-5 in score), 807 (1.2e-6) and small steps on 904 and 814; prvsiyan's A Square Deal merged them with v73. From their packings all three wider-move hopper runs on n = 807 moved it by 1.2e-6, and all four on n = 422 by 3.5e-7 to 5.8e-7; the contact polish added 1.1e-7 on 422, and seven more runs found nothing. These 1.9e-6 are small steps on top of samanyu1808's packings: thank you for sharing them.


# Notes of v75 (1 December, moved out of the notebook)

**A polish pass (v75).** prvsiyan's A Square Deal listed v74 with other digit strings (equal to 10 digits). Seven focused hopper runs on the sizes that had kept moving gave only 2e-9, so we polished all 29 sizes changed since v66: n = 694 moved by 3.7e-7 in score, 817 by 1.3e-7 (the LP that had failed on it before now solved), 754 by 3.4e-8, 965 and 539 by 5e-9; the hopper on the polished n = 817 then found 1.0e-8 and a last polish 2.0e-7. In all 7.9e-7 below v74.


# Notes of v76 (1 December, moved out of the notebook; v76 was published as notebook 75 but not submitted, because jazivxt's Boxed In Sub went lower first)

**JoeGun's new k² + 1 packings (v76).** prvsiyan's A Square Deal again listed our v75 with other digit strings (equal to 10 digits). Four more hopper runs on n = 694 and 817 and a polish pass over the 63 sizes changed since v50 gave only 8e-9 (n = 754 most). JoeGun's #279 of 1 December then brought new packings for n = 626, 677 and 730 (the sizes k² + 1 for k = 25, 26, 27): each side is now k + 0.5126331, 1.6e-5 shorter than before, 1.8e-6 in score. Six wider-move hopper runs and a contact polish on them found nothing more, so these three packings are JoeGun's as they are: thank you for sharing them. In all 1.8e-6 below v75.


# Notes of v77 (1 December, moved out of the notebook)

**Built on jazivxt's Boxed In of 1 December (v77).** jazivxt's Boxed In Sub brought new packings for n = 785, 867, 626, 677, 730, 694, 876 and 505, 7.1e-5 below our v76. From their n = 785 the contact polish gained 4.8e-6 in score, the wider-move hopper on the polished packing 1.1e-6, and a second polish 3.4e-7; on n = 677 the hopper gained 2.4e-7 and the polish 3.6e-7. The closure step then carried the new n = 677 to its neighbours: without its border row and column it gives n = 626, and with an L-shaped border added it gives n = 730 (6e-7 each). The other five sizes moved only by margins, and more hopper runs found nothing. In all 8.0e-6 below jazivxt's file (and below mizeroluckygall's merge of it), made from their packings: thank you, jazivxt.


# Notes of v78 (1 December, moved out of the notebook)

**A search-loop win on n = 816 (v78).** Two notebooks listed v77 again: prvsiyan's A Square Deal with other digit strings (equal to 10 digits), and jinusun's Merge+Hopper with n = 539 2.0e-8 tighter. Our search loop (delete-one starts for Ross Wade's hopper) had meanwhile found a new n = 816 from n = 817 without one square: 1.1e-5 in score. Four wider-move hopper runs on it then gained up to 1.2e-5 more, and the contact polish 7.5e-7; seven further runs gave only 2.5e-9, so this size has settled for now. In all 2.3e-5 below v77. More hopper runs on n = 785 and 677 found nothing.


# Notes of v79 (1 December, moved out of the notebook)

**n = 816 again (v79).** Evgen Dvorkin's Deep EDA & Analogies and prvsiyan's A Square Deal listed v78 with a tighter n = 539 (3.4e-8 in score) and small margins on n = 754 and 867; we took these rows and polished them (539 and 754 by 4e-8 more). The n = 816 found by the search loop in v78 was not settled after all: one of two new wider-move hopper runs moved it by another 4.8e-5, the largest single step of the day, and five more runs on the new packing found nothing. On n = 785 the hopper and the polish added 8.6e-7. In all 4.9e-5 below their file: thank you, Evgen Dvorkin, for n = 539.


# Notes of v80 (1 December, moved out of the notebook)

**Built on samanyu1808's new packings (v80).** samanyu1808's sis-submit v2 of 1 December brought a new n = 750 (1.0e-4 in score), 544 (2.8e-5) and 698 (1.5e-6); prvsiyan's A Square Deal merged them with our v79. These fresh packings still had room: on n = 544 two rounds of the wider-move hopper gained 7.8e-5 and the contact polish 3.6e-5 more, on n = 750 the hopper gained 3.7e-5 and the polish 3.0e-6, and the polish took 1.7e-7 from n = 698. A fourth round found nothing. In all 1.5e-4 below their merge, made from samanyu1808's packings: thank you, samanyu1808.


# Notes of v81 (1 December, moved out of the notebook)

**A search-loop win on n = 749 (v81).** JoeGun's #135 of 1 December tightened our v80 on n = 750 (1.3e-6 in score) and 544 (7.3e-7); we took both rows. Meanwhile the search loop (delete-one starts for Ross Wade's hopper) had found a new n = 749: 7.8e-5. The wider-move hopper on it gained 8.0e-6 more and the contact polish 2.1e-6; seven more hopper runs gave at most 6e-7. The polish also took 7e-8 from JoeGun's n = 750. In all 8.9e-5 below JoeGun's file; thank you, JoeGun, for n = 750 and 544.


# Notes of v82 (2 December, moved out of the notebook)

**samanyu1808's second batch (v82).** samanyu1808's sis-submit v2 of 1 December, 23:10 KST, brought 21 new or tighter packings: n = 701 (4.7e-5 in score), 595 (4.6e-5), 686 (2.2e-5), 547 (1.4e-5), 648 (1.2e-5) and 16 smaller ones, 1.5e-4 in all. Their file was 3.9e-5 above our v81, so v81 stayed first; v82 puts their packings together with v81. Unlike their earlier batch, these were already tight: the contact polish added 2.9e-7 on n = 755, 8.6e-8 on 698 and margins elsewhere, and of thirteen hopper runs only one on n = 595 moved noticeably (1.6e-7). So almost all of the 1.5e-4 is samanyu1808's work: thank you, samanyu1808.


# Notes of v83 (2 December, moved out of the notebook)

**n = 749 and 876 again (v83).** jinusun's Merge+Hopper of 2 December listed v82 with n = 749, 876 and 750 tighter (9.1e-7 in all). We did not take their rows; instead the wider-move hopper ran again on our own n = 749 and 876: one run of four moved 749 by 1.0e-6 and one of two moved 876 by 4.0e-7, and a second round with the contact polish added 1.3e-7 and 1.5e-8. In all 1.6e-6 below v82 and 6.8e-7 below their file. Before this, v82 had taken samanyu1808's 21 new packings of 1 December (1.5e-4; details in NOTES.md).


# Notes of v84 (2 December, moved out of the notebook)

**A polish step on n = 749 (v84).** lucifer19's Think. Select. Reclose of 2 December listed v83 with n = 750 4.2e-9 tighter; we took that row. The contact polish then moved our n = 749 by 1.3e-7 in score (the hopper had found nothing more on it), took 7e-9 more from 750, and the search loop 8e-10 from 686. In all 1.3e-7 below their file: a small step, made with the same tools as the earlier ones. Thank you, lucifer19, for n = 750. v83 before it had moved n = 749 and 876 with the wider-move hopper (1.6e-6; details in NOTES.md).


# Notes of v85 (2 December, moved out of the notebook)

**A polish pass (v85).** Evgen Dvorkin's Deep EDA & Analogies of 2 December listed v84 with n = 686 4.3e-10 tighter and margins of 4e-11 on eight sizes; we took those rows. The contact polish over the 35 sizes changed since v76 then gained 1.5e-8 (n = 542 7.1e-9, 785 5.0e-9, 551 2.6e-9), and the search loop 2.8e-9 on n = 542. In all 1.8e-8 below their file: a small step, the hopper found nothing larger this morning. Thank you, Evgen Dvorkin. Earlier steps of 1-2 December (n = 749, 750, 816, 876, samanyu1808's packings) are described in NOTES.md.


# Notes of v86 (2 December, moved out of the notebook)

**Built on Malyshev Danil's and Daksh Bhalala's new packings (v86).** On 2 December Daksh Bhalala (Top 2.54% | 22.083716, 11:56 KST) and Malyshev Danil (Living Atlas, 12:27 KST, from their notebook Fresh Records Certified) published the same 34 new packings on top of our v85: 3.0e-3 in score, the largest step of the week (n = 333 6.0e-4, 746, 692, 418, 498, 495, 372 about 2e-4 each). jazivxt's Boxed In added a new n = 500 (1.5e-4) and 591 (1.1e-4). These fresh packings still had room: the wider-move hopper gained 6.5e-5 on n = 418, 4.8e-5 on 692, 2.1e-5 on 500, and the contact polish 1.6e-4 over sixteen sizes (692, 746, 865, 418, 759, 495 ...); in all 2.9e-4 below their file. Thank you, Malyshev Danil, Daksh Bhalala and jazivxt.


# Notes of v87 (2 December, moved out of the notebook)

**More room in the 2 December packings (v87).** prvsiyan's A Square Deal polished the new packings of Malyshev Danil and Daksh Bhalala further (25 sizes, 4.8e-5 below v86 on them); we took those rows. The contact polish then gained 4.5e-5 on the sizes v86 had not touched (n = 818, 698, 875, 422, 976), and the wider-move hopper 1.3e-5 more (818, 698, 875, 374). In all 1.1e-4 below v86 and 2.8e-4 below their file. v86 before it had taken the 34 new packings of 2 December (3.0e-3) and moved them by 2.9e-4 (details in NOTES.md). Thank you, prvsiyan, Malyshev Danil and Daksh Bhalala.


# Notes of v88 (2 December, moved out of the notebook)

**A search-loop win on n = 874 (v88).** jazivxt's Boxed In Sub tightened our v87 on 20 sizes (7.2e-5 in score: n = 761, 816, 972, 626, 677, 730 ...) and JoeGun's #91 on eight (1.6e-5: 972, 865, 536 ...); we took the better row of each. Our search loop had meanwhile found a new n = 874 (1.4e-5, Ross Wade's hopper from a delete-one start). The closure step carried jazivxt's tighter n = 730 to n = 626 and 677, the wider-move hopper gained 4.7e-7 on 761 and the polish 2.5e-7 on 972, 874, 816. In all 1.4e-5 below their file. Thank you, jazivxt and JoeGun.


# Notes of v89 (2 December, moved out of the notebook)

**A polish step (v89).** Evgen Dvorkin's Deep EDA & Analogies of 2 December tightened v88 on n = 818, 761, 626, 677 and margins on seven more sizes (5.1e-7 in score); we took those rows. The contact polish then moved n = 818 by 1.5e-6, 761 by 1.1e-6 and 626 and 677 by 2.7e-7 each, and the hopper 874 by 1.1e-8: in all 3.2e-6 below their file. Thank you, Evgen Dvorkin. v88 before it had a new n = 874 from the search loop and jazivxt's and JoeGun's tighter rows (details in NOTES.md).


# Notes of v90 (2 December, moved out of the notebook)

**n = 372, 746 and 785 (v90).** avazaku's Contact Residual Search of 2 December added residual-LP margins to v89 (2.4e-8); we took those rows. Our search loop had found a tighter n = 785 (1.2e-6), and a wider-move hopper round on n = 372 and 746 (sizes v86 had only polished) followed by the contact polish moved 372 by 9.4e-6 and 746 by 2.1e-6. In all 1.3e-5 below their file. Thank you, Sargis Khachatryan.


# Notes of v91 (2 December, moved out of the notebook)

**A polish pass (v91).** jinusun's NB Dissected of 2 December listed v90 with n = 818 and 730 tighter (7.8e-7); we did not take their rows, but took Malyshev Danil's tighter n = 730 (2.9e-7) from the Living Atlas. Seven hopper runs on 818, 730, 761, 816 and 749 found nothing, so we polished again: n = 818 moved by 1.8e-6 in two passes, 761 by 2.8e-7, 746 by 1.7e-7, and 23 more sizes by margins; the closure step took n = 902 from 963. In all 2.0e-6 below their file and 2.8e-6 below v90. Thank you, Malyshev Danil.


# Notes of v92 (3 December, moved out of the notebook)

**Polish again (v92).** Evgen Dvorkin's Deep EDA & Analogies of 2 December listed v91 with margins of 2.3e-9 on n = 818, 761 and 746; we took those rows. One more contact polish pass moved n = 818 by 8.0e-7, 761 by 5.8e-7 and 746 by 8.2e-8 (these three keep giving way to the polish), and two hopper runs gave 3e-8: in all 1.5e-6 below their file. Thank you, Evgen Dvorkin. v91 before it had polished the sizes changed since v85 and taken Malyshev Danil's tighter n = 730 (details in NOTES.md).


# Notes of v93 (3 December, moved out of the notebook)

**A small step (v93).** kozykappa's LP polish of 3 December listed v92 with other digit strings (9e-13 lower, equal to 10 digits). A polish pass over 22 recently changed sizes gave 2.7e-7 (n = 761 2.3e-7, 972 4.2e-8), the search loop a tighter n = 973 (8.1e-8, then 5.0e-8 more by the polish), and eight hopper runs only 1.2e-8 on 761: in all 4.2e-7 below their file. v92 before it had polished n = 818, 761 and 746 (details in NOTES.md).


# Notes of v94 (3 December, moved out of the notebook)

**n = 785 again (v94).** Areeb Ali's Window Peel and Evgen Dvorkin's Deep EDA & Analogies of 3 December listed v93 with margins of about 1e-9; we took those rows. One of four wider-move hopper runs then moved n = 785 by 7.8e-7 and the contact polish 1.4e-7 more; the polish also took 8.1e-8 from 972 and 4.2e-8 from 973. In all 1.05e-6 below their files and 1.0e-6 below the frontier that asteriospanoras's Live Frontier Atlas tracks. Thank you, Areeb Ali and Evgen Dvorkin.


# Notes of v95 (3 December, moved out of the notebook)

**A search-loop win on n = 864 (v95).** avazaku's Contact Residual Search and asteriospanoras's Live Frontier Atlas of 3 December reached v94 with prvsiyan's tighter n = 865 and small margins (4.6e-8); we took those rows. Our search loop had found a new n = 864 (2.1e-5, Ross Wade's hopper from a delete-one start); the wider-move hopper then gained 3.5e-6 more and the contact polish 3.8e-6, and on n = 865 the hopper and the polish gained 2.9e-6. In all 3.2e-5 below their file. Thank you, prvsiyan and Sargis Khachatryan.


# Notes of v96 (3 December, moved out of the notebook)

**n = 874 and more polish (v96).** Areeb Ali's Window Peel of 3 December tightened our v95 on n = 864 and 865 (5.9e-8); we took those rows. The search loop had found a tighter n = 874 (5.5e-6, Ross Wade's hopper from a delete-one start); hopper runs on it found nothing more, but the contact polish gave 4.8e-7 on it, 2.2e-6 on n = 864 and 9.8e-7 on 865 in two passes. In all 9.2e-6 below their file. Thank you, Areeb Ali. v95 before it had a new n = 864 from the search loop (details in NOTES.md).


# Notes of v97 (3 December, moved out of the notebook)

**Built on JoeGun's #107 (v97).** JoeGun's #107 of 3 December tightened our v96 on 30 sizes (3.1e-4 in score: n = 798 1.1e-4, 875, 644, 902, 963, 577, 642, 692 ...). From their packings the wider-move hopper gained 1.3e-5 on n = 965, 1.3e-6 on 875 and 1.2e-6 on 798, and the contact polish 3.1e-6 on 644 and 1.4e-6 more on 965, 875, 798. In all 2.1e-5 below their file, made from their packings: thank you, JoeGun.



# Notes of v98 (3 December, moved out of the notebook)

**n = 877 (v98).** jazivxt's Boxed In Sub of 3 December tightened our v97 on n = 926 (9.5e-5 in score), 935 (5.8e-5), 877 and 864 (1.5e-4 in all); we took those rows. 926 and 935 were already tight (no hopper or polish step), but on n = 877 the wider-move hopper gained 1.8e-6 and the contact polish 6.3e-7, and a polish pass over 20 recent sizes added 1.8e-8. In all 2.4e-6 below their file. Thank you, jazivxt. v97 before it was built on JoeGun's #107 (details in NOTES.md).



# Notes of v99 (3 December, moved out of the notebook)

**Our own hopper on n = 875, 692, 730, 972 (v99).** jinusun's Merge+Hopper of 3 December (06:13 UTC) listed v98 with n = 875, 644, 692 and 12 smaller sizes tighter (5.1e-5). As before, we did not take their rows, nor the rows of later files that build on them; instead the wider-move hopper ran again on our own packings: n = 875 gained 2.1e-5 (one run of three), 692 1.3e-5 (two rounds) and 4.6e-7 more from the contact polish, 730 6.7e-7 and 5.0e-7 from the polish, 972 8.4e-7. On these four sizes our sides are now equal to or below theirs. n = 644 did not move in 25 hopper runs of 900 s from six kinds of start (ours, JoeGun's #107, Malyshev Danil's, our v86, sigmaborov's, delete-one starts from 645), so their 644 stays 1.4e-5 lower. jazivxt's Boxed In Sub (07:31 UTC) then brought a new n = 936 (1.2e-4) and a tighter 935; we took those two rows (thank you, jazivxt) and made 626 and 677 from our own n = 730 without its border row and column (2.5e-6; jazivxt's file has the same closure). This version is 1.5e-4 below v98 and 1.0e-4 below jinusun's file, but 1.6e-5 above jazivxt's, whose n = 644, 746, 864 and 992 are within 5e-8 of jinusun's rows.



# What did not work: rows moved out of the notebook (v101)

| Idea | Result |
|---|---|
| Uphill moves (Metropolis walk over jammed packings) | 8 runs of 600 s from known pre-jump packings: none got back to the known better one |
| Delete-one start at n = 904 (n = 905 minus one square) | after 1,500 s the new basin jams at 30.56326, 3.7e-4 above ours; 8 seeds end there |
| Fault-line DP with more gadgets; single-block designs for k^2 + 1 | 0 sizes; a 45-degree block cannot go below f = 1/2 + 1/(2D) (n = 677: 0.5208) |
| One square added to the largest hole of the n - 1 packing | compacted side about 5e-2 above ours (n = 636): too far |
| Delete-one starts below 44 recently improved sizes (64 sizes) | 8 wider-move hopper runs: 0 (closest n = 984, 2.7e-3 above) |
| Wider-move hopper on the 28 November packings of jazivxt (556, 451, 707, 698, 746, 694, 927, 692) and JoeGun (694, 866, 923, 991, 754, 593) | 23 runs of 600 s: 0 apart from JoeGun's 692 (v56); later runs won on 593 (v59) and on jazivxt's tighter 694 (v60) |



# Version history v1 to v118 (moved out of the notebook in v101 and v104 to v124)

| Version | LB | What it added |
|---|---|---|
| v118 (notebook 116) | 22.0815386 | Areeb Ali's 540, polish pass on 962 (closures), 540, 926 (1.0e-8) |
| v117 (notebook 115) | 22.0815386 | jazivxt's tighter 926 with polish here (6.7e-7) |
| v116 (notebook 114) | 22.0815393 | polish on 962 and its closures (2.2e-8) |
| v115 (notebook 113) | 22.0815393 | hopper and polish on n = 962, closures to 901 and 842 (2.7e-6) |
| v114 (notebook 112) | 22.0815419 | Areeb Ali's tighter 694 with polish here (2.3e-7) |
| v113 (notebook 111) | 22.0815422 | jazivxt's new 926, 877, 694 and dennis6886's 548, hopper and polish here (9.8e-5) |
| v112 | (not published) | hopper on n = 548 and neighbours; superseded by v113 |
| v111 (notebook 110) | 22.0816401 | n = 807 from the search loop and polish (1.3e-7) |
| v110 (notebook 109) | 22.0816402 | small rows of other notebooks, polish pass (8.5e-9) |
| v109 (notebook 108) | 22.0816402 | jazivxt's new n = 877 with hopper and polish here (5.6e-6) |
| v108 (notebook 107) | 22.0816458 | polish pass: n = 877 (2.3e-8) |
| v107 (notebook 106) | 22.0816458 | Malyshev Danil's n = 502 with polish here (8.4e-6) |
| v106 (notebook 105) | 22.0816542 | n = 464 from the search loop and polish, Areeb Ali's 686 (1.8e-6) |
| v105 (notebook 104) | 22.0816560 | n = 460 from the search loop, jazivxt's new rows of 5 Dec, hopper on 509 (5.4e-5) |
| v104 (notebook 103) | 22.0817101 | other public notebooks' rows (incl. those built on jinusun's) and alex chilton's 962, with hopper, polish and closures here (3.6e-5) |
| v103 (notebook 102) | 22.0817464 | samanyu1808's new packings of 33 sizes with hopper and polish here (4.2e-4) |
| v102 (notebook 101) | 22.0821646 | jazivxt's new 874, 815, 998, 758 with hopper and polish here (2.0e-4) |
| v101 (notebook 100) | 22.0823611 | n = 935 from a delete-one start: hopper and polish in turns (3.5e-5) |
| v100 (notebook 99) | 22.0823963 | n = 925 from a delete-one start: hopper and polish in turns (1.26e-4) |
| v99 (notebook 98) | 22.0825224 | hopper and polish on n = 875, 692, 730, 972, jazivxt's 936, closure to 626 and 677 (1.5e-4) |
| v98 (notebook 97) | 22.0826764 | hopper and polish on n = 877, jazivxt's 926 and 935 (2.4e-6) |
| v97 (notebook 96) | 22.0828333 | hopper and polish on JoeGun's #107 packings (2.1e-5) |
| v96 (notebook 95) | 22.0831684 | n = 874 from the search loop, polish on 864, 865, 874 (9.2e-6) |
| v95 (notebook 94) | 22.0831776 | n = 864 from the search loop, hopper and polish on 864 and 865 (3.2e-5) |
| v94 (notebook 93) | 22.0832093 | hopper and polish on n = 785, polish on 972, 973 (1.05e-6) |
| v93 (notebook 92) | 22.0832103 | polish pass, n = 973 from the search loop (4.2e-7) |
| v92 (notebook 91) | 22.0832107 | polish on 818, 761, 746 (1.5e-6) |
| v91 (notebook 90) | 22.0832122 | polish pass (818, 761, 746 ...), Malyshev Danil's n = 730 (2.8e-6) |
| v90 (notebook 89) | 22.0832150 | n = 785 from the search loop, hopper and polish on 372 and 746 (1.3e-5) |
| v89 (notebook 88) | 22.0832281 | polish on Evgen Dvorkin's tighter rows (3.2e-6) |
| v88 (notebook 87) | 22.0832318 | n = 874 from the search loop (1.4e-5), jazivxt's and JoeGun's rows |
| v87 (notebook 86) | 22.0833179 | polish and hopper on the remaining 2 Dec packings, prvsiyan's rows (1.1e-4) |
| v86 (notebook 85) | 22.0834234 | hopper and polish on 36 new packings of 2 Dec (2.9e-4 below them) |
| v85 (notebook 84) | 22.0867202 | polish pass over 35 sizes (1.8e-8), Evgen Dvorkin's margins |
| v84 (notebook 83) | 22.0867202 | polish on n = 749 (1.3e-7), lucifer19's n = 750 |
| v83 (notebook 82) | 22.0867204 | hopper and polish on n = 749 and 876 (1.6e-6) |
| v82 (notebook 81) | 22.0867219 | samanyu1808's 21 new packings (1.5e-4), polish here (5.4e-7) |
| v81 (notebook 80) | 22.0868767 | n = 749 from the search loop, hopper and polish (8.9e-5) |
| v80 (notebook 79) | 22.0869674 | hopper and polish on samanyu1808's new n = 544, 750, 698 (1.5e-4) |
| v79 (notebook 78) | 22.0872534 | n = 816 hopper step (4.8e-5), n = 785, Evgen Dvorkin's n = 539 (4.9e-5) |
| v78 (notebook 77) | 22.0873023 | n = 816 from the search loop, hopper and polish (2.3e-5) |
| v77 (notebook 76) | 22.0873255 | polish and hopper on jazivxt's new n = 785 and 677, closure to 626 and 730 (8.0e-6) |
| v76 (notebook 75) | (not submitted) | JoeGun's new n = 626, 677, 730 (1.8e-6); jazivxt went lower first |
| v75 (notebook 74) | 22.0874066 | polish pass over the sizes changed since v66, hopper on n = 817 (7.9e-7) |
| v74 (notebook 73) | 22.0874074 | hopper and polish on samanyu1808's n = 807 and 422 (1.9e-6) |
| v73 (notebooks 71-72) | (not submitted) | n = 785 and 843, second hopper round on samanyu1808's packings (4.65e-5); its gains are in this file |
| v72 (notebook 70) | 22.0875039 | hopper and polish on samanyu1808's new packings (4.7e-5) |
| v71 (notebook 69) | 22.0882573 | polish of JoeGun's tighter n = 694 (1.4e-6) |
| v70 (notebook 68) | 22.0882598 | n = 927 from the search loop (7.6e-6) |
| v69 (notebook 67) | 22.0882674 | polish of Malyshev Danil's new n = 874 (5.9e-6) and five others |
| v68 (notebook 66) | 22.0882910 | n = 694 below JoeGun's #172 (1.6e-5) |
| v67 (notebook 65) | 22.0883298 | n = 817 again from avazaku's tighter packing (2.3e-6); 965, 973 |
| v66 (notebook 64) | 22.0883325 | n = 817 and 995 (1.0e-8) |
| v65 (notebook 63) | 22.0883325 | two more hopper rounds on n = 817 (3.8e-8) |
| v64 (notebook 62) | 22.0883325 | n = 817 and 746 below JoeGun's #134 (7.3e-6) |
| v63 (notebook 61) | (not submitted) | n = 973 from the search loop (4.2e-8) |
| v62 (notebook 60) | 22.0885727 | n = 593 below JoeGun's new packing (9.2e-5); polish of their 38 new sizes |
| v61 (notebook 59) | 22.0889892 | contact polish of samanyu1808's tighter n = 410 (2.4e-6) |
| v60 (notebook 58) | 22.0889957 | n = 694 below jazivxt's tighter packing (7.9e-6) |
| v59 (notebook 57) | 22.0890054 | n = 593 from the search loop (2.4e-5) |
| v58 (notebook 56) | 22.0890290 | contact polish of jazivxt's new n = 927, 754, 694 (2.1e-8) |
| v57 (notebook 55) | 22.0891149 | two more polish rounds on n = 692, 698, 540 (2.1e-8) |
| v56 (notebook 54) | 22.0891150 | n = 692 below JoeGun's new packing (4.0e-6) |
| v55 (notebook 53) | 22.0891615 | contact polish of the newest rows from jazivxt and JoeGun (3.4e-8) |
| v54 (notebook 52) | 22.0891623 | n = 491 again, from jazivxt's tighter packing (9.1e-5) |
| v53 (notebook 51) | 22.0892983 | n = 491 from n = 492 minus one square (2.0e-4) |
| v52 (notebook 50) | 22.0895033 | wider-move hopper: n = 451, 410, 635 |
| v51 | (not submitted) | n = 410 |
| v50 (notebook 49) | 22.0897964 | wider-move hopper on jazivxt's n = 545 (3.6e-4) |
| v45 to v49 (notebooks 43 to 48) | 22.0910393 ... 22.0906322 | n = 654 and 816 from n + 1 minus one square; hopper on 603, 508, 692, 694, 932; new page with live cells |
| v43 (notebook 41) | 22.0916418 | contact polish of v42's changes |
| v42 (notebook 40) | 22.0916428 | n = 992 again, n = 451 |
| v40, v39, v38, v37, v36 | 22.0917838 ... 22.0922573 | n = 842, 992, 904, 740, 864, 695 |
| v1 to v35 | 22.1070927 ... 22.0925521 | de Winter's s(299) and s(305), the first hopper records, merges of the public files |

(v44 was not submitted: JoeGun's #109 came out lower while it was running.)



# Notes of v100 (3 December, moved out of the notebook)

**A new n = 925 from the search (v100).** The newest run of jinusun's Merge+Hopper (3 December) is jazivxt's Boxed In Sub with n = 935 tighter (3.6e-5), 5.3e-5 below our v99; kmmmvs's Public Merge Daily 261203 is jazivxt's file. We again did not take jinusun's rows. Instead we screened 17 delete-one starts for n = 925, 934 and 935 and ran the hopper on the 10 best: jazivxt's new n = 926 minus one square went 4.4e-5 below our n = 925 under Ross Wade's hopper, and the contact polish and the wider-move hopper in turns added 8.2e-5 (polish 2.3e-5, hopper 5.4e-5, polish 5.1e-6). In all 1.26e-4 on one size: this version is 7.4e-5 below jinusun's file and 1.1e-4 below jazivxt's. Thank you, jazivxt, for the n = 926 it started from. The same screens on 935 came within 3.4e-4 of our side but did not win, and n = 644 is still 1.4e-5 behind the files that carry jinusun's row.



# Notes of v101 (4 December, moved out of the notebook)

**Our own n = 935 (v101).** Since v100 every notebook above this one in the score-sorted list is a merge that carries jinusun's Merge+Hopper rows (n = 935, 644, 963, 902, 746 ...); avazaku's SquareCraft is lowest, 2.0e-5 below this file. We do not merge those rows, so we searched the sizes ourselves. One of the delete-one starts from jazivxt's n = 936 went 3.5e-5 below our n = 935 after four rounds of Ross Wade's hopper and the contact polish in turns (1.3e-6 short of jinusun's 935). On n = 644, 934, 874, 876, 691 and 797 the same chains stopped 6e-4 to 6e-3 above our sides. This version is 3.5e-5 below v100. The notes of v46 to v100, the full version table and the longer list of ideas that did not work are now in `NOTES.md`, which keeps this page shorter.



# Notes of v102 (4 December, moved out of the notebook)

**jazivxt's new packings (v102).** jazivxt's Boxed In Sub of 4 December brought four new packings of their own: n = 874 (7.1e-5 below ours), 815 (5.4e-5), 998 (3.3e-5) and 758 (2.5e-5), and a polish of our n = 925 (3.0e-7). We took those rows (thank you, jazivxt) and ran the wider-move hopper and the contact polish on them: n = 758 moved 9.6e-6 more and n = 874 3.0e-6 more. This version is 2.0e-4 below v101. jazivxt's file stays 7.4e-6 lower through sizes whose rows build on jinusun's Merge+Hopper (644, 935, 902, 963 ...), which this notebook does not merge. Our own n = 935 from v101 is kept.

# Notes of v103 (5 December, moved out of the notebook)

**samanyu1808's new packings (v103).** samanyu1808's sis-submit v2 (certified + search) of 5 December brought new packings of their own on 33 sizes: n = 694 (1.0e-4 below ours), 543 (4.8e-5), 988 (4.1e-5), 382 (3.5e-5), 502, 464, 867 (3.0e-5 each), 508, 755, 793, 548 and 22 smaller (4.1e-4 in all). None of these sizes had moved in jinusun's files, so we took the rows (thank you, samanyu1808) and ran the wider-move hopper and the contact polish on them: n = 543 moved 4.2e-6 more, 460 1.2e-6, 508 1.2e-6. This version is 4.2e-4 below v102 and 2.4e-4 below samanyu1808's file, whose remaining lead on 644, 935 and a few other sizes came from rows that build on jinusun's Merge+Hopper, which this notebook did not merge up to v103.


# Notes of v104 (5 December, moved out of the notebook)

**Rows of other public notebooks (v104).** Up to v103 this notebook left out every row that builds on jinusun's Merge+Hopper, so the merges listed above it stayed about 2.2e-5 lower. From v104 it also takes lower rows from other people's public notebooks (still nothing directly from jinusun's), each credited to the earliest file we hold with it: n = 644 (1.7e-5), 998, 746 (Kaliden Aiarys), 935 (seshurajup), 626, 972, 902, 963 (avazaku's SquareCraft), 677, 730 (Malyshev Danil), 686, 642, 992 (samanyu1808), 864, 749, 877 (jazivxt), 965 (kmmmvs), 818, 867 (Areeb Ali), and n = 962, tightened by alex chilton's basin hopping (6.4e-6) and again by Areeb Ali. Most of these packings trace back to jinusun's Merge+Hopper. Thank you all; together they are 3.59e-5 below v103.

Our own part: the wider-move hopper and the contact polish on these rows (n = 749 2.0e-7, 972, 686, 818, 644 and nine more) and closures of the new 962 to 842 and 901: 3.9e-7. This version is 3.6e-5 below v103 and 3.9e-7 below Areeb Ali's merge, the best public notebook when it was built.


# Notes of v105 (5 December, moved out of the notebook)

**A new n = 460 from the search loop, and jazivxt's new rows (v105).** The search loop found a new packing of n = 460 (8.1e-6 below v104) with the wider-move hopper from a fresh seed; one more round of hopper and contact polish took it 1.3e-7 further. On 5 December jazivxt's Boxed In Sub brought new rows: n = 877 (1.7e-5 below ours), 509 (1.3e-5), 692, 686, 694 and small steps on 842, 901, 962 (3.0e-5 in all; thank you, jazivxt). The hopper then moved jazivxt's n = 509 another 1.5e-5 and 692 1.9e-7. Our own part is 2.4e-5, so this version is 5.4e-5 below v104 and 2.4e-5 below jazivxt's file, the best public notebook when it was built.


# Notes of v106 (5 December, moved out of the notebook)

**A new n = 464 from the search loop (v106).** The wider-move hopper with a fresh seed found a new packing of n = 464 (3.1e-7 below v105), and the contact polish then took it another 1.3e-6, a large step for a polish: the new layout had slack the hopper left. Areeb Ali's merge of 5 December 09:57 UTC tightened n = 686 by 1.1e-7 and carries smaller steps on 868 and 591 (thank you, Areeb Ali); the polish moved those and n = 877 a little more. This version is 1.8e-6 below v105 and 1.7e-6 below Areeb Ali's merge, the best public notebook when it was built.


# Notes of v107 (5 December, moved out of the notebook)

**A new n = 502 (v107).** Malyshev Danil's Living Atlas of 5 December 11:19 UTC carries a new packing of n = 502, 6.6e-6 below the earlier one (it traces back to jinusun's NB Dissected of 11:03 UTC; this notebook takes it from Malyshev Danil's public notebook, thank you). The hopper found little on it, but the contact polish moved it another 1.8e-6. This version is 8.4e-6 below v106, 3.5e-6 below Malyshev Danil's merge and 1.8e-6 below jinusun's NB Dissected of 12:24 UTC, the lowest public notebook when it was built.


# Notes of v108 (6 December, moved out of the notebook)

**A polish pass (v108).** Within a few hours of v107, three public notebooks (penguin069, lucifer19, dennis6886) listed copies of it, one or two of them 1e-10 lower through n = 875. This version adds our own step: a hopper round on the fresh n = 502, 509, 460, 464 (nothing this time) and a contact polish pass over the 18 sizes that changed on 5 December, which moved n = 877 by 2.3e-8. It is 2.3e-8 below v107 and 2.2e-8 below the lowest of those copies; a small step, written down as one.


# Notes of v109 (6 December, moved out of the notebook)

**jazivxt's new n = 877 (v109).** jazivxt's Boxed In Sub of 5 December 16:52 UTC brought a new packing of n = 877 (4.7e-6 below ours) and tightened our n = 464 (1.5e-7), 928 and 543 (thank you, jazivxt). Three hopper seeds on the new n = 877 all moved it about 4.4e-7 more, and the contact polish another 1.6e-7. This version is 5.6e-6 below v108 and 6.0e-7 below jazivxt's file, the best public notebook when it was built.


# Notes of v110 (6 December, moved out of the notebook)

**Copies and a small step (v110).** Within hours of v109, six public notebooks listed copies of it with steps of 1e-10 to 4e-9 (Kaliden Aiarys, Areeb Ali, Nevska, Sargis Khachatryan, alex chilton, jinusun), mostly on n = 540 and 749. This version takes the small rows from other people's notebooks (n = 540 and 749 as in Areeb Ali's merge of 6 December 00:45 UTC, first tightened by Kaliden Aiarys; n = 875, 849 from prvsiyan; thank you), then a contact polish pass over the 60 sizes that changed since v99 moved n = 540 (2.0e-9), 749 (1.9e-9), 698, 874 and a few more. In all it is 8.5e-9 below v109 and 3.7e-9 below the lowest public notebook when it was built. A small step, written down as one: the hopper found nothing new this round, and the search loop keeps running.


# Notes of v111 (6 December, moved out of the notebook)

**A new n = 807 from the search loop (v111).** The wider-move hopper with a fresh seed found a new packing of n = 807 (4.1e-8 below v110); four more hopper seeds found nothing on it, and the contact polish took it another 8.7e-8. This version is 1.3e-7 below v110 and below jinusun's NB Dissected of 6 December 03:20 UTC (a copy of v110 with n = 548 9e-10 tighter), the lowest public notebook when it was built.


# Notes of v113 (6 December, moved out of the notebook)

**jazivxt's new packings of 6 December (v113).** jazivxt's Boxed In Sub of 6 December 07:54 UTC brought new rows: n = 926 (7.3e-5 below ours), 877 (1.2e-5) and 694 (1.2e-5) (thank you, jazivxt). The hopper moved the new n = 877 another 4.4e-7 and the contact polish 1.7e-7; the hopper found nothing more on 926 and 694. This version also carries the tighter n = 548 from dennis6886's Verified Packing Lab (6 December 07:17 UTC, the same value first appeared in jinusun's NB Dissected; thank you, dennis6886) with 1.5e-9 of polish here (a v112 with only that row was built but not published, because jazivxt's file came out first). In all this version is 9.8e-5 below v111 and 6.1e-7 below jazivxt's file, the best public notebook when it was built.


# Notes of v114 (6 December, moved out of the notebook)

**A tighter n = 694 (v114).** jazivxt's new n = 694 of 6 December was tightened twice the same day: by jinusun's NB Dissected (8.1e-8) and then by Areeb Ali's Where the Last Gaps Hide (12:51 UTC, 1.2e-7 below ours). This version takes Areeb Ali's row (thank you; nothing is taken from jinusun's notebooks directly). Our own hopper had found nothing on 694, but the contact polish moved Areeb Ali's row another 1.1e-7. This version is 2.3e-7 below v113 1.1e-7 below Areeb Ali's merge and 6.2e-8 below Evgen Dvorkin's Deep EDA of 13:15 UTC, the lowest public notebook when it was built.


# Notes of v115 (7 December, moved out of the notebook)

**n = 962 and its closures (v115).** jinusun's NB Dissected found 5.8e-7 on n = 962 on 6 December, a sign that the size still had slack. Four hopper seeds here: one moved n = 962 by 3.7e-7, and the contact polish took it 4.9e-7 further (8.5e-7 in all). Our n = 901 and 842 are this n = 962 with its border removed (closure), so they moved with it: 8.8e-7 and 9.1e-7. This version is 2.7e-6 below v114 and 2.1e-6 below jinusun's NB Dissected of 14:11 UTC, the lowest public notebook when it was built.


# Notes of v116 (7 December, moved out of the notebook)

**One more step on n = 962 (v116).** Within hours of v115, Areeb Ali's merge listed a copy of it 2.4e-11 lower. Five more hopper seeds on n = 962 found nothing, but the contact polish moved it another 7.2e-9, and the closures to n = 901 and 842 followed (7.4e-9 and 7.7e-9). In all 2.2e-8 below v115: a small step, written down as one.


# Notes of v117 (7 December, moved out of the notebook)

**A tighter n = 926 (v117).** jazivxt's Boxed In Sub of 6 December 20:16 UTC tightened their own new n = 926 by another 5.7e-7 (thank you, jazivxt). The hopper found only 1.2e-9 more on it, but the contact polish moved it 1.0e-7. This version is 6.7e-7 below v116 and 1.0e-7 below jazivxt's file, the best public notebook when it was built.


# Notes of v118 (7 December, moved out of the notebook)

**A polish pass (v118).** Areeb Ali's merge of 6 December 21:48 UTC listed v117 with n = 540 2.1e-9 tighter (thank you, Areeb Ali; the row is taken here). A contact polish pass on the sizes that moved most recently found 2.3e-9 on n = 962 (2.4e-9 and 2.5e-9 more on 901 and 842 through the closures), 2.1e-9 on 540 and 1.0e-9 on 926. In all 1.0e-8 below v117, 8.2e-9 below Areeb Ali's merge and 3.8e-9 below Sargis Khachatryan's Contact Residual Search, the lowest public notebook when it was built: a small step, written down as one.


# Notes of v119 to v121 (7 December, moved out of the notebook)

**More polish on n = 926 (v120, v121).** Copies of v119 and v120 with a few 1e-10 more (prvsiyan's A Square Deal, 7 December 03:45 and 08:08 UTC; the rows are taken here, thank you) were listed above this notebook twice. Hopper seeds on n = 926, 694, 798, 877 and 509 found nothing more, but contact polish passes kept moving n = 926: 4.7e-8 in v120, and in v121 two longer passes (900 s, LP limit 300 s) 1.8e-8. In all 1.8e-8 below v120 and its copies, the lowest public notebooks when this version was built.

**New n = 926 and 694 (v119).** jinusun's NB Dissected (7 December 00:11 UTC) published new layouts of n = 926 (4.0e-6 below v118) and 694; Areeb Ali's Where the Last Gaps Hide (00:48 UTC) carried both, 3.2e-8 tighter. The rows here come from Areeb Ali's notebook, not from jinusun's files (thank you both). The hopper found 3.9e-8 more on n = 926 and the contact polish 1.4e-6 more on it and 6.1e-8 on 694; ten small rows of other public notebooks add 5.4e-11. In all 5.6e-6 below v118 and 1.5e-6 below Areeb Ali's file, the lowest public notebook when this version was built.


# Notes of v123 (8 December, moved out of the notebook)

**A polish sweep (v123).** Exact copies of v122 (Areeb Ali 7 December 22:14, Sargis Khachatryan 22:40, Sung Heo 23:55 and prvsiyan 8 December 04:51 UTC) were listed above this notebook and pushed it out of the top three. One contact polish pass over every size n = 2 ... 1000 (240 s each; most sizes have nothing left and return in seconds) moved eight rows by 1e-11 ... 1.3e-10 (most: 639, 993, 916): 3.8e-10 in all. The step is small and is published for that reason only (the usual minimum here is 1e-8).


# Notes of v122 (8 December, moved out of the notebook)

**jazivxt's new n = 864 (v122).** jazivxt's Boxed In Sub (7 December 19:48 UTC) brought a new n = 864, 1.9e-5 below v121 (thank you, jazivxt; the row is taken here), and became the lowest public notebook; copies of v121 by Areeb Ali and Sung Heo were listed above this notebook as well, which pushed it out of the top three. Five wider-move hopper seeds on the new n = 864 and one each on 863 and 865 found nothing, the contact polish only 2.5e-12. What this version adds is one more long contact polish pass on n = 926 (2.2e-9): in all 2.2e-9 below jazivxt's file. The step is small and is published because this notebook was out of the top three (the usual minimum here is 1e-8).


# Notes of v124 and v125 (8 December, moved out of the notebook)

**alex chilton's new packings (v125).** alex chilton's Fault-line DP + Basin Hopping (8 December 09:08 UTC) found new packings of eight sizes, 2.8e-3 below v123 in all: n = 234 (1.2e-3), 261 (4.8e-4), 273 (3.5e-4), 209 (3.4e-4), 240 (3.3e-4), 308 (9.1e-5), 229 (2.3e-5) and 271 (thank you, alex chilton; the rows are taken here). Their file and Areeb Ali's merge of it (10:18 UTC) were listed above this notebook. The contact polish moves the new rows only 1e-12 each; what this version adds is the polish sweeps built for v124 (not published): a contact polish pass over every size and eleven chained passes on the rows that kept moving (most: 639, 993, 870), 2.3e-9 below Areeb Ali's file. The step is small and is published because this notebook was out of the top three (the usual minimum here is 1e-8); the wider-move hopper on the eight new rows comes next.

**Polish sweeps (v123).** Exact copies of v122 pushed this notebook out of the top three on 8 December; one contact polish pass over every size n = 2 ... 1000 moved eight rows by 3.8e-10.


# Notes of v125 and v126 (8-9 December, moved out of the notebook)

**Penguin's new n = 367 (v126).** Penguin's Squares Certified Periodic Weld Tight Dec08 (8 December 15:06 UTC) brought a new n = 367, 2.3e-4 below v125 (thank you, Penguin; the row is taken here, with Areeb Ali's n = 916 of 14:16 UTC, 7e-12). All five wider-move hopper seeds here moved the fresh n = 367 a further 4.8e-4, and the contact polish 1.25e-5 more, 5.0e-4 below Penguin's file. Areeb Ali's Where the Last Gaps Hide (15:53 UTC) had already reached the same packing, equal to 1e-12, an hour before our hopper ran, so this version ties with their file (and with jinusun's of 16:11 UTC); the packing is credited to Areeb Ali as the first. It is published because this notebook dropped out of the top three (the usual minimum here is 1e-8).

**alex chilton's new packings (v125).** alex chilton's Fault-line DP + Basin Hopping (8 December 09:08 UTC) found new packings of eight sizes, 2.8e-3 below v123 (n = 234, 261, 273, 209, 240, 308, 229, 271; thank you, alex chilton; the rows are taken here), and v125 added the polish sweeps built for v124 (2.3e-9).


# Notes of v127 (9 December, moved out of the notebook)

**Penguin's new n = 491 (v127).** Penguin's Squares Certified Two Packings Dec08 (8 December 15:35 UTC) brought a new n = 491, 6.4e-4 below v125 (thank you, Penguin; the row is taken here). All five wider-move hopper seeds on the fresh n = 491 moved it a further 4.5e-5, and the contact polish 3e-7 more; with the n = 367 below (2.3e-5 under Penguin's own 367) this version is 6.8e-5 below Penguin's file, the lowest public notebook when it was built. (v126, the n = 367 alone, was pushed but not submitted: by the time it ran, Penguin's n = 491 was public.)

# Notes of v128 (9 December, moved out of the notebook)

**samanyu1808's new rows (v128).** samanyu1808's sis-submit v2 (certified + search, 8 December 20:27 UTC) brought new packings of 19 sizes, 9.0e-5 below v127 (most: 923, 508, 410, 590, 962, 509; thank you, samanyu1808; the rows are taken here). One wider-move hopper seed on each of the seven freshest moved n = 509 by 2.9e-6 and 590 by 2.9e-7, the contact polish on all 19 added 8.7e-7 more (most: 991, 805, 509), and removing squares from samanyu1808's new n = 962 gave a better n = 901 (4.2e-6): 8.2e-6 below samanyu1808's file. jinusun's NB Dissected (20:50 UTC) is 1.5e-6 lower than this version, mainly through its own n = 974; this notebook does not take rows from jinusun's files, so it is second for now.

# Notes of v129 and v130 (9 December, moved out of the notebook)

**974 and 988 (v129, not published alone).** On the evening of 8 December (UTC) three more notebooks built on samanyu1808's 19 new rows: jinusun's NB Dissected (20:50 UTC) tightened two of them, n = 974 (9.2e-6) and 988 (5.2e-7), and Evgen Dvorkin's Deep EDA & Analogies (21:46 UTC) and Sargis Khachatryan (avazaku)'s Contact Residual Search (22:11 UTC) carried them, polished a little further. This notebook does not take rows from jinusun's files; it takes these two from avazaku's notebook (thank you, avazaku and Evgen; jinusun found them first). The contact polish here moved 974 by 7.7e-8 and 988 by 8.1e-9 more, and a wider-move hopper moved 912 by 1.2e-8. Every other size of their files is the same as v128 or higher: v128's own 901 (4.2e-6), 509 (3.1e-6), 590, 991 and 805 keep this notebook below them.

**842 (v130).** alex chilton's Fault-line DP + Basin Hopping (8 December 21:08 UTC) cut a new n = 842 out of samanyu1808's new n = 901 by removing an L-shaped border: 2.8e-6 below the 842 here (thank you, alex chilton; the row is taken here). This notebook's own 901 is lower than samanyu1808's but does not give a smaller box, so alex's cut is the better 842. Their file is lower than ours on that size only; this version is 4.2e-6 below it.

# Notes of v131 (9 December, moved out of the notebook)

**Polish (v131).** jazivxt's Boxed In Sub (9 December 02:32 UTC) and Areeb Ali's Mapping the Packing Frontier (02:50 UTC) took v130 and polished n = 974 (and jazivxt also 991) by 1.5e-9 to 5.9e-9, which put both above this notebook in the listing. Another contact-polish pass here, starting from jazivxt's 991 (4.3e-10, credited), found 2.5e-8 more on 991 and 7.1e-9 on 974: 2.6e-8 below jazivxt's file. A wider-move hopper on seven of the fresh sizes (654, 462, 992, 686, 991, 988, 410) and on 842 found nothing this time.

# Notes of v132 (9 December, moved out of the notebook)

**974 (v132).** jazivxt's Boxed In Sub (9 December 06:51 UTC) brought a tighter n = 974: the same layout as before with the squares moved by about 2e-3, 2.0e-5 below v131 (thank you, jazivxt; the row is taken here). Kaliden Aiarys's copy of v131 (06:46 UTC) had tightened 962 and 805 by 2.1e-10 and 5.3e-11 (credited). A contact polish here moved the new 974 by 8.0e-8 more: 8.0e-8 below jazivxt's file.

# Notes of v133 (9 December, moved out of the notebook)

**974 again (v133).** Evgen Dvorkin's Deep EDA & Analogies (9 December 10:16 UTC) is v132 with n = 805 tightened by 8.7e-11, listed above it. A wider-move hopper on jazivxt's new 974 (four seeds, best 5.9e-8) followed by the contact polish gave 2.0e-8 more than v132's polish, and Areeb Ali's n = 991 of 06:50 UTC (3.3e-9 below v132) and Evgen's 805 are taken with credit: 2.3e-8 below Evgen's file and 2.0e-8 below alex chilton's Fault-line DP of 09:14 UTC (v132 with Areeb's 991).

# Notes of v134 (10 December, moved out of the notebook)

**Polish (v134).** Kaliden Aiarys (9 December 11:16 UTC) tightened n = 805 of v133 by 4.7e-10; jinusun's NB Dissected (12:02 UTC) and leoprovorov's Room for One More (12:58 UTC) carry the same 805 and were listed above v133. A hopper on 974, 991 and 805 found nothing this time; three contact-polish passes found 7.8e-9 on 974, 1.8e-9 on 805 and 5.1e-10 on 991: 1.0e-8 below their files.

# Notes of v135 (10 December, moved out of the notebook)

**842 (v135).** jinusun's NB Dissected (9 December 13:26 UTC, compared only) found a tighter n = 842 (2.3e-8 below v134), and Evgen Dvorkin's Deep EDA & Analogies (14:27 UTC) carried a tighter one still (2.6e-8; thank you, Evgen; the row is taken here from Evgen's notebook). The contact polish here moved it 4.4e-9 more; with v134's own 974, 805 and 991 this version is 1.5e-8 below Evgen's file and 4.8e-9 below jinusun's newest (14:51 UTC, compared only). (A hopper and polish on this notebook's own 842 had found nothing.)

