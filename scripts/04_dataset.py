"""Stack all chips into memory-mapped arrays and assign spatial splits.

Splits are drawn per 2-degree cell so that no region is in two splits: 70 % train, 15 % validation, 15 % test.
Everything inside the European/Mediterranean box is kept apart as 'europe' (never used for training).

Outputs (data/work/ds/)
  x.npy      uint16 [N, 12, 128, 128]   target B02 B03 B04 B8A B11 B12, then the same bands of the reference
  truth.npy  float32 [N, 128, 128]      Carbon Mapper plume, ppm*m (zeros for background chips)
  scl.npy    uint8 [N, 128, 128]        scene classification of the target
  meta.csv   one row per chip: id, kind (pair/background), split, q_kgh, sza, lat, lon, sector, europe, ...
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

DS = C.WORK / "ds"


def split_of(lat, lon, europe):
    if europe:
        return "europe"
    key = f"{int(np.floor(lat / 2))}_{int(np.floor(lon / 2))}".encode()
    h = int(hashlib.md5(key).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"


def main():
    DS.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(C.WORK / "plumes.csv")[["plume_id", "lat", "lon", "wind", "wdir", "country", "place", "t"]]
    a = pd.read_csv(C.WORK / "chips" / "pairs.csv").merge(p, left_on="id", right_on="plume_id").drop(columns="plume_id")
    a["kind"] = "pair"
    b = pd.read_csv(C.WORK / "chips" / "background.csv")
    b["kind"], b["europe"] = "background", False
    m = pd.concat([a, b], ignore_index=True)
    m["split"] = [split_of(r.lat, r.lon, r.europe) for r in m.itertuples()]
    n = len(m)
    x = np.lib.format.open_memmap(DS / "x.npy", "w+", np.uint16, (n, 12, 128, 128))
    tr = np.lib.format.open_memmap(DS / "truth.npy", "w+", np.float32, (n, 128, 128))
    sc = np.lib.format.open_memmap(DS / "scl.npy", "w+", np.uint8, (n, 128, 128))
    sza = np.zeros(n)
    for i, r in enumerate(m.itertuples()):
        z = np.load(C.WORK / "chips" / ("pairs" if r.kind == "pair" else "background") / f"{r.id}.npz")
        x[i, :6], x[i, 6:] = z["tgt"], z["ref"]
        tr[i] = z["truth"] if "truth" in z else 0
        sc[i] = z["scl"]
        sza[i] = z["sza"]
        if i % 1000 == 0:
            print(f"  {i}/{n}", flush=True)
    m["sza"] = sza
    m.to_csv(DS / "meta.csv", index=False)
    x.flush(); tr.flush(); sc.flush()
    print(m.groupby(["kind", "split"]).size().unstack(0))


if __name__ == "__main__":
    main()
