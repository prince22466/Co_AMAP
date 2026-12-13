# Shrink an enlarged n=190 donor with movable tilted groups

Build an initially legal rectangle from S13 n=180 or n=182 plus
a short strip of full-sized tiles. Move toward the 13.9920 square
through five rectangular stages. In the collective arm, small
contact-connected donor groups move coherently during the first
two stages, while the actual strip interface is already free to
deform; then let every tile move. The matched free arm uses the
same starts, rectangle schedule, and final verifier. Compare two
wall orientations and two strip heights for each donor.

All 16 starts are legal with all 190 unit squares in the larger
rectangle. No run yields a fixed-angle repair. Strain remains far
above numerical noise: best final residual 0.06619 in the collective
arm and 0.06348 in the free arm; median 0.07913 and 0.08289,
respectively. The positive legal-stripe control certifies under all
three pinned v20 routes. The collective motion did not overcome the
topology of this particular enlarged strip; retire the schedule rather
than tuning more starts. No submission offer.

With earlier lattice and calibration module paths:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lattice/block_strip190.py s13.csv lattice/block_strip190_receipt.json
