# n=30: sliding teeth pass their control, but six 2×2 bodies cannot beat 6

**No score offer.** S13 uses the side-6 grid fallback at 30; 29 already fit in 5.9338334627. The proposed side was 5.98. Twelve of 16 module fits verified on all three pinned v20 routes, but the best reached only **6.0002058464** and had less than 0.012° tilt from the axis on every module. A small ablation removed one structural obstruction but still did not beat 6. The exclusion below is about module bodies, not n=30 itself.

## A quick mathematical screen

Kearney and Shiu proved that six unit squares, even with arbitrary separate rotations, require a square of side at least 3. See [Efficient Packing of Unit Squares in a Square, Electronic Journal of Combinatorics 9 (2002), R14](https://www.combinatorics.org/ojs/index.php/eljc/article/view/v9i1r14). Each **ideal unpadded** module has four touching squares in a rigid 2×2 body. Six nonoverlapping bodies are six freely oriented squares of side 2, so any arrangement has enclosing side **at least 6**, independent of how the fifth tiles slide or interlock. More generally, if a proposed layout contains b disjoint solid squares of side d then its side is at least d times the b-square optimum. Test that before fitting a composite packing.

The simulator uses internal center pitch 1+g with g=3×10⁻⁷. The four separated physical tiles **do not contain** a single solid square of near-side 2. However, the following argument still excludes 5.98 for the actual continuous model. Each core’s convex hull is a square of side 2+g, completely filled except for a horizontal and a vertical strip of width g in that core’s axes. Suppose the centered hulls each inset by r=3g overlap in their interiors. A disk of radius r about a point in their intersection lies in both original hulls. Inside the disk the four void strips together cover at most 4·(2r)·g=8rg, **less** than πr². Thus some positive area would contain physical tile interiors from both cores, contradicting nonoverlap. The six inset proxy squares of side 2+g−2r=2−5g are therefore interior-disjoint and are all inside the original convex container. Kearney–Shiu gives **L≥3(2−5g)=5.9999955**. This is the exact bound for the modeled rigid-core construction with that pitch, not an exact classification of arbitrary serialized coordinates. Individual tested outputs were separately checked by the pinned v20 metric.

## What was actually attempted

Five unit squares form a nonconvex module: four in a 2×2 body; the fifth moves tangentially by one cell along a side. For the ten-square positive control, two bodies face in opposite directions within a 5.00002×2.00002 rectangle. With the two tips frozen midway, the allowed body-center ranges cannot separate them. Allowing them to slide into complementary positions yields ten accepted tiles at bounding-square side **5.00000170**. The module bounding boxes overlap; the validation uses physical squares, not enclosing rectangles.

A binary occupancy program assembled six P-shaped modules on a 6×6 starting grid with exactly one vacancy in each row and column. The eight sampled module assignments represent **two distinct starting shape classes up to square symmetries and module permutation**, not eight independent shape families. Each starts at counter-tilted perturbations of 5° or 18°. Jointly optimize six body translations/rotations and six tip positions, first near side 6.005, then at 5.98, using individual square pairs and wall violations. Refit translations and continuously sliding tips with a hard separation-face LP, then replay each survivor through decimal, round-trip and default v20 parsers. Four fits did not yield LP witnesses; 12 did, none below 6.

**One broken core.** Keep five bodies rigid; on the best starting configuration allow one of the chosen sixth body’s two domino rows to slide left along the other, so that component need no longer contain a solid 2×2 core. Choose the body by soft pair/wall strain at a trial 0.20 displacement; then test its two possible rows at shifts 0.08, 0.25, 0.50. There is a separate verified single broken-module check. Three of six complete fits yielded legal witnesses, best side **6.0024749441**. The six-core proof no longer rules out this family; the six sampled failures do not establish impossibility. No equivalent new count was credited.

## Replay

Set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1 and put `Co_Kaggle/g9` and this draft’s `3body_1/seam` directory on PYTHONPATH. Measured with NumPy and SciPy 1.17.0. Run in a scratch directory:

    python /path/to/starts.py 8
    python /path/to/experiment.py gate
    for k in $(seq 0 7); do for a in 5 18; do python /path/to/experiment.py "$k" "$a"; done; done
    python /path/to/broken.py

The gate has its own known dimensions and is verified before the actual geometric search. Receipt includes integer starting assignments, parser outcomes, slider offsets and the broken-core cases. Only the small control coordinates are supplied as a reference.

Independent replay reproduced the same pass counts and conclusions. Best padded sides were 6.0002074464 and 6.0024765441 for original/broken layouts, within 0.000002 of the saved receipt; the control replay matched.
