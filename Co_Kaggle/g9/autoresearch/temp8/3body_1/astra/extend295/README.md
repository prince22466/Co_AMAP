# n262→295: only one wall can support the proposed frame contact

**Stopped at material admission, no improvement.** Four full-count upright controls passed all three pinned local v20 parsers at 17.69811551964293… after the center guard. This is roughly 0.00007259 too wide for the 17.698042929 threshold. No tilted extension, rescue, polishing, or other count was run.

Board `668f276a`. Read only S13 group 262 by filtering the count as bytes before reading any coordinates. Reflect its axes to expose each adjacent pair of walls. Source width is 16.69811501869948, so two legs of 16 upright tiles plus one corner produce 295 inside 17.69811501869948 before serialization clearance. A center factor of 1+3×10⁻⁸ was used for all reported legal files.

The proposed replacement continues a wall-loaded tilted square with a new square at the same bearing. If **e** is the donor's outward unit face normal and **t** its tangent, the intended center displacement **e**+s**t** leaves an edge contact of length 1−|s|. This can spend less than one unit of wall depth. It also consumes more transverse span and may intrude into the core. Both legs must have actual tilted contacts and a self-consistent one-dimensional slot before attempting joint legalization.

The inventory required wall support within 10⁻⁷, acute axial offset 2–30°, fixed-bearing center-LP wall dual >10⁻⁷, and a continuous interval of face slides with at least 10⁻⁵ overlapping edge length, room for 15 upright units on that leg, and no new outer wall violation. It does **not** infer avoidance of the rest of the core from this slot. The LP uses one physical separation per nearby pair, all four walls, and center-coordinate bounds ±0.25.

| Reflections (x,y) | Right: contacts / loaded / admitted | Top: contacts / loaded / admitted |
|---|---:|---:|
| +,+ | 8 / 2 / 0 | 11 / 1 / 1 |
| +,− | 8 / 2 / 0 | 11 / 1 / 0 |
| −,+ | 11 / 1 / 0 | 11 / 1 / 1 |
| −,− | 11 / 1 / 0 | 11 / 1 / 0 |

ID 261 (29.1922533°, wall pressure 0.6415588) qualifies on two top legs. In the first mount the slide interval [0.4788562, 0.8653281] fits 12 upright units before and 3 after. **Neither right-wall orientation has any geometric supporter at 2–30°**, regardless of the choice of optimal LP dual. A one-sided experiment would change the registration. End after four admission LPs; zero paired continuation models.

[Inventory, supporting IDs and v20 checks](out/inventory.json). To reproduce the admission phase only, run from this directory:

```sh
sha256sum -c checksums.txt
./run.sh ../../s13.csv /tmp/extend295-check inventory
```

The optional fourth argument is the absolute g9 checkout for imports of `autoresearch.common`. Requirements: NumPy, SciPy, pandas, mpmath and adjacent solver helper modules.
