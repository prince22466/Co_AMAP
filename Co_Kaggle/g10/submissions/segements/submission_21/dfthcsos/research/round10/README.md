# Round 10 — seven-bit grouped orbital compression

The best independently and officially verified speedup remains
**13.063731919×** vs Submission 14. The 15× target is unchanged. The research
resumed with native seven-bit training rather than rounding a real solution.

[Structure lane: method, measured errors, resource screen and certificate](structure/STRUCTURE.md).
Training discrete angle words improved the B=111 grouped PSD error
from 186.427 to 158.351 mHa compared with equal-budget frozen words. The
B=126 version reached 32.395 mHa. Both exceed the 20 mHa limit. The
unrestricted error certificate for every balanced subset of B≤95
original rows (without learning new words) exceeds the limit, at
20.493 mHa for B=95. The independent rerun of the certificate matched
the original JSON and all 100 exhaustive toy subsets passed.

No new candidate or official score; the other native training lanes
are recorded separately. No derived binaries are included.
