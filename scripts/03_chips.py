"""Cut Sentinel-2 chips (128 x 128 px at 20 m = 2.56 km) for validation pairs and for plume-free backgrounds.

Every chip holds the target scene and a reference: the per-pixel median of up to three earlier clear scenes of the
same tile (10-120 days before). Bands B02 B03 B04 B8A B11 B12 (uint16) plus the scene classification (SCL).
For validation pairs the Carbon Mapper plume (ppm*m) is resampled to the chip grid as truth.

Usage
  run.sh scripts/03_chips.py pairs        real plumes with a Sentinel-2 scene within 3 h
  run.sh scripts/03_chips.py background   plume-free chips (sources on other dates + random offsets)
  run.sh scripts/03_chips.py europe       European/Mediterranean sources, 12 clear scenes each (2017-2026)
Output: data/work/chips/{kind}/{id}.npz, data/work/chips/{kind}.csv
"""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
import requests
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

N = 128
HALF = N * C.PIX / 2
CHIPS = C.WORK / "chips"
_cat = None


def cat():
    global _cat
    if _cat is None:
        _cat = pystac_client.Client.open(C.STAC, modifier=pc.sign_inplace)
    return _cat


def retry(f, *a, n=4, **k):
    for i in range(n):
        try:
            return f(*a, **k)
        except Exception:
            if i == n - 1:
                raise
            time.sleep(2 * (i + 1))


def grid(item, lon, lat):
    """Chip transform in the scene's UTM CRS, snapped to the 20 m pixel grid."""
    epsg = int(str(item.properties.get("proj:epsg") or item.properties["proj:code"]).split(":")[-1])
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    x0 = np.floor((x - HALF) / C.PIX) * C.PIX
    y1 = np.floor((y + HALF) / C.PIX) * C.PIX
    return epsg, (x0, y1 - N * C.PIX, x0 + N * C.PIX, y1)


def read(item, band, bounds):
    href = item.assets[band].href
    with rasterio.open(href) as src:
        w = from_bounds(*bounds, transform=src.transform)
        out = (N, N)
        return src.read(1, window=w, out_shape=out, boundless=True, fill_value=0,
                        resampling=Resampling.nearest if band == "SCL" else Resampling.average)


def stack(item, bounds, scl=False, bands=None):
    bands = bands or C.BANDS
    a = np.stack([retry(read, item, b, bounds) if b in bands else np.zeros((N, N)) for b in C.BANDS]).astype(np.uint16)
    return (a, retry(read, item, "SCL", bounds).astype(np.uint8)) if scl else a


def references(item, lon, lat, k=3):
    t = pd.Timestamp(item.datetime)
    s = retry(lambda: list(cat().search(collections=[C.S2], intersects={"type": "Point", "coordinates": [lon, lat]},
                                        datetime=f"{(t - pd.Timedelta(days=120)).date()}/{(t - pd.Timedelta(days=10)).date()}",
                                        query={"eo:cloud_cover": {"lt": 10}, "s2:mgrs_tile": {"eq": item.properties["s2:mgrs_tile"]}}).items()))
    s = sorted(s, key=lambda i: i.datetime, reverse=True)[:k]
    return s


def offset(item_id):
    """L2A products processed with baseline 04.00 or later (from 25 Jan 2022, also reprocessed ones) store
    reflectance * 10000 + 1000. The processing date is the last part of the product id."""
    return 1000 if item_id.split("_")[-1][:8] >= "20220125" else 0


def chip(item, lon, lat):
    epsg, b = grid(item, lon, lat)
    tgt, scl = stack(item, b, scl=True)
    refs = references(item, lon, lat)
    if not refs:
        return None
    # target and reference are stored without the offset, as reflectance * 10000 (0 = no data)
    tgt = np.where(tgt > 0, np.clip(tgt.astype(np.int32) - offset(item.id), 1, None), 0).astype(np.uint16)
    r = []
    for i in refs:
        x = stack(i, b, bands=["B11", "B12"]).astype(np.float32)   # the reference is only used for B11/B12
        r.append(np.where(x > 0, np.clip(x - offset(i.id), 1, None), np.nan))
    r = np.stack(r)
    ref = np.nan_to_num(np.nanmedian(r, axis=0)).astype(np.uint16)
    sza = item.properties.get("s2:mean_solar_zenith")
    meta = dict(epsg=epsg, bounds=np.array(b), sza=np.nan if sza is None else float(sza),
                s2_id=item.id, refs=",".join(i.id for i in refs))
    return dict(tgt=tgt, ref=ref, scl=scl, **meta)


def truth(url, epsg, bounds):
    dst = np.zeros((N, N), np.float32)
    tr = rasterio.transform.from_bounds(*bounds, N, N)
    # one GET for the whole (small) file: reading it range by range goes through a redirect each time
    data = retry(lambda: requests.get(url, timeout=120).content)
    with rasterio.MemoryFile(data) as mf, mf.open() as src:
        a = src.read(1).astype(np.float32)
        a[~np.isfinite(a)] = 0
        reproject(a, dst, src_transform=src.transform, src_crs=src.crs, src_nodata=0, dst_transform=tr,
                  dst_crs=f"EPSG:{epsg}", dst_nodata=0, resampling=Resampling.average)
    return dst


def save(path, c):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **c)
    tmp.replace(path)


def run(jobs, kind, fn):
    out = CHIPS / kind
    out.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in out.glob("*.npz")}
    jobs = [j for j in jobs if j["id"] not in done]
    print(f"{kind}: {len(jobs)} chips to do, {len(done)} already there", flush=True)
    rows, fails = [], 0
    idx = CHIPS / f"{kind}.csv"
    lock = threading.Lock()

    def one(j):
        try:
            r = fn(j, out)
        except Exception as e:
            return ("fail", j["id"], repr(e)[:120])
        if r:
            with lock:
                pd.DataFrame([r]).to_csv(idx, mode="a", header=not idx.exists(), index=False)
        return r

    with ThreadPoolExecutor(24) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            if isinstance(r, tuple):
                fails += 1
                if fails <= 5:
                    print("  fail", r[1], r[2], flush=True)
            elif r:
                rows.append(r)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} ok {len(rows)} fail {fails}", flush=True)
    print(f"{kind}: {len(rows)} new chips, {fails} failed")


def do_pairs():
    p = pd.read_csv(C.WORK / "plumes.csv")
    pr = pd.read_csv(C.WORK / "pairs.csv").merge(p, on="plume_id")
    pr = pr[(pr.cloud < 40) & (pr.nodata < 50) & pr.con_tif.notna()]
    pr = pr.sort_values("dt_h", key=abs).drop_duplicates("plume_id")
    jobs = [dict(id=r.plume_id, s2=r.s2_id, lon=r.lon, lat=r.lat, con=r.con_tif, q=r.q_kgh, dt=r.dt_h,
                 sector=r.sector, europe=r.europe, source=r.source) for r in pr.itertuples()]

    def fn(j, out):
        item = retry(lambda: cat().get_collection(C.S2).get_item(j["s2"]))
        c = chip(item, j["lon"], j["lat"])
        if c is None:
            return None
        c["truth"] = truth(j["con"], c["epsg"], c["bounds"])
        save(out / f"{j['id']}.npz", c)
        return dict(id=j["id"], s2_id=j["s2"], q_kgh=j["q"], dt_h=j["dt"], sector=j["sector"], europe=j["europe"],
                    source=j["source"], truth_px=int((c["truth"] > 0).sum()),
                    cloud_frac=float(np.isin(c["scl"], [3, 8, 9, 10]).mean()))
    run(jobs, "pairs", fn)


def do_background(n=6000, seed=0):
    """Plume-free scenes: known sources on dates without a plume in the catalogue, shifted 3-15 km so the chip
    does not contain the source, and the plume sites themselves on random other dates (labelled 'site')."""
    rng = np.random.default_rng(seed)
    s = pd.read_csv(C.WORK / "sources.csv")
    s = s[~s.europe]                                   # European sources stay out of training
    pick = s.sample(n, replace=True, random_state=seed)
    jobs = []
    for i, r in enumerate(pick.itertuples()):
        d = rng.uniform(3, 15) / 111.0
        a = rng.uniform(0, 2 * np.pi)
        lat = r.lat + d * np.sin(a)
        lon = r.lon + d * np.cos(a) / np.cos(np.radians(r.lat))
        year = int(rng.integers(2018, 2027))
        jobs.append(dict(id=f"bg{i:05d}", lon=lon, lat=lat, year=year, sector=r.sector))

    def fn(j, out):
        its = retry(lambda: list(cat().search(collections=[C.S2], intersects={"type": "Point", "coordinates": [j["lon"], j["lat"]]},
                                              datetime=f"{j['year']}-01-01/{j['year']}-12-31",
                                              query={"eo:cloud_cover": {"lt": 15}}, max_items=40).items()))
        if not its:
            return None
        item = its[int(np.random.default_rng(hash(j["id"]) % 2**32).integers(len(its)))]
        c = chip(item, j["lon"], j["lat"])
        if c is None or (c["tgt"][4] == 0).mean() > 0.1:
            return None
        save(out / f"{j['id']}.npz", c)
        return dict(id=j["id"], s2_id=item.id, sector=j["sector"], lon=j["lon"], lat=j["lat"],
                    cloud_frac=float(np.isin(c["scl"], [3, 8, 9, 10]).mean()))
    run(jobs, "background", fn)


def do_europe(k=12):
    """Every European/Mediterranean source, centred on the source, on k clear scenes spread over 2017-2026:
    gives the local scene noise (detectability) and the detections the model makes there."""
    s = pd.read_csv(C.WORK / "sources.csv")
    s = s[s.europe]
    jobs = [dict(id=f"eu{int(r.source):05d}", source=int(r.source), lon=r.lon, lat=r.lat, sector=r.sector,
                 country=r.country) for r in s.itertuples()]

    def fn(j, out):
        its = retry(lambda: list(cat().search(collections=[C.S2], intersects={"type": "Point", "coordinates": [j["lon"], j["lat"]]},
                                              datetime="2017-04-01/2026-11-30", query={"eo:cloud_cover": {"lt": 10}}).items()))
        if not its:
            return None
        its = sorted(its, key=lambda i: i.datetime)
        pick = [its[int(round(x))] for x in np.linspace(0, len(its) - 1, min(k, len(its)))]
        rows = []
        for n, item in enumerate(pick):
            cid = f"{j['id']}_{n:02d}"
            if (out / f"{cid}.npz").exists():
                continue
            try:
                c = chip(item, j["lon"], j["lat"])
            except Exception:
                continue
            if c is None or (c["tgt"][4] == 0).mean() > 0.1:
                continue
            save(out / f"{cid}.npz", c)
            rows.append(dict(id=cid, s2_id=item.id, source=j["source"], sector=j["sector"], country=j["country"],
                             lon=j["lon"], lat=j["lat"], t=str(item.datetime),
                             cloud_frac=float(np.isin(c["scl"], [3, 8, 9, 10]).mean())))
        if rows:
            idx = CHIPS / "europe.csv"
            with LOCK:
                pd.DataFrame(rows).to_csv(idx, mode="a", header=not idx.exists(), index=False)
        return None
    run(jobs, "europe", fn)


LOCK = threading.Lock()

if __name__ == "__main__":
    {"pairs": do_pairs, "background": do_background, "europe": do_europe}[sys.argv[1]]()
