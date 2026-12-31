"""Extract or reshape the Federal Reserve nominal curve snapshot."""

import csv
import gzip
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "curve.csv.gz"


def extract(source):
    with gzip.open(source, "rt") as src, io.StringIO() as dst:
        for _ in range(9):
            next(src)
        rows = csv.DictReader(src)
        names = ["Date"] + [f"SVENY{i:02}" for i in range(1, 31)]
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(names)
        for row in rows:
            if row["SVENY30"] != "NA":
                writer.writerow([row[key] for key in names])

        DATA.write_bytes(gzip.compress(dst.getvalue().encode(), mtime=0))


def panel(folder, full=False):
    import numpy as np

    with gzip.open(DATA, "rt") as src:
        rows = list(csv.reader(src))[1:]
    if not full:
        rows = [row for row in rows if row[0] >= "2012-01-01"]
    raw = np.array([row[1:] for row in rows], dtype=float)
    assert np.isfinite(raw).all()
    changes = np.diff(raw, axis=0)
    y, x = changes[1:], changes[:-1]
    t, n = y.shape
    with (folder / "panel.csv").open("w") as out:
        print("id,time,y,x", file=out)
        for i in range(n):
            for j in range(t):
                print(i + 1, j + 1, y[j, i], x[j, i], sep=",", file=out)
    (folder / "weights.json").write_text(
        json.dumps({"kind": "rook_grid", "grid_rows": 1, "grid_cols": n})
    )
    return {"n": n, "t": t, "rows": n * t, "start": rows[2][0], "end": rows[-1][0]}


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(sys.argv[2])
    else:
        print(panel(Path(sys.argv[1]), "--full" in sys.argv))
