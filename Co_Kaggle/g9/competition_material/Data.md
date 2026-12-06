# Submission data

Source: [Kaggle data page](https://www.kaggle.com/competitions/squares-in-squares/data).

Submit a single CSV with one row per placed unit square.

| Column | Meaning |
|---|---|
| id | Unique integer row identifier |
| n | Puzzle size, 1 through 1000 |
| square_id | Square index, 0 through n-1 |
| x | Center x-coordinate |
| y | Center y-coordinate |
| angle | Rotation in radians |

Use plain decimal literals (scientific notation allowed), not symbolic expressions. A complete submission has 500,500 data rows. Partial submissions may omit entire puzzles; for each included puzzle, provide all n squares.

```csv
id,n,square_id,x,y,angle
0,1,0,0.5,0.5,0
1,2,0,0.5,0.5,0
2,2,1,1.5,0.5,0
```

Preserve decimal precision during serialization. [sample_submission.csv](sample_submission.csv) is the existing repository baseline; its full checksum has not been compared against Kaggle.
