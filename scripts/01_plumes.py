"""Clean the Carbon Mapper CH4 catalogue, cluster plumes into sources and find coincident Sentinel-2 scenes.

Outputs
  data/work/plumes.csv   one row per plume (clean columns, source id)
  data/work/sources.csv  one row per source (cluster of plumes within 500 m)
  data/work/pairs.csv    plume x Sentinel-2 L2A scene taken within MAX_DT_H hours
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pystac_client
from shapely.geometry import Point, shape
from sklearn.cluster import DBSCAN

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

KEEP = ["plume_id", "plume_latitude", "plume_longitude", "datetime", "country", "place", "ipcc_sector",
        "instrument", "gsd", "emission_auto", "emission_uncertainty_auto", "wind_speed_avg_auto",
        "wind_direction_avg_auto", "plume_bounds", "plume_tif", "con_tif"]
SECTOR = {"Oil & Gas (1B2)": "oil_gas", "Solid Waste (6A)": "waste", "Coal Mining (1B1a)": "coal",
          "Livestock (4B)": "livestock", "Wastewater (6B)": "wastewater", "Energy Industries (1A1)": "energy"}


def clean():
    d = pd.read_csv(C.PLUMES, low_memory=False, encoding="utf-8", usecols=KEEP)
    d = d.rename(columns={"plume_latitude": "lat", "plume_longitude": "lon", "emission_auto": "q_kgh",
                          "emission_uncertainty_auto": "q_unc", "wind_speed_avg_auto": "wind",
                          "wind_direction_avg_auto": "wdir"})
    d["t"] = pd.to_datetime(d.datetime, format="mixed", utc=True)
    d["sector"] = d.ipcc_sector.map(SECTOR).fillna("other")
    d = d.drop(columns=["datetime", "ipcc_sector"]).dropna(subset=["lat", "lon"])
    # sources: DBSCAN on great-circle distance, 500 m
    xy = np.radians(d[["lat", "lon"]].to_numpy())
    lab = DBSCAN(eps=0.5 / 6371.0, min_samples=1, metric="haversine", algorithm="ball_tree").fit_predict(xy)
    d["source"] = lab
    lo, la, hi, ha = C.EUROPE
    d["europe"] = d.lon.between(lo, hi) & d.lat.between(la, ha)
    s = d.groupby("source").agg(lat=("lat", "mean"), lon=("lon", "mean"), n=("plume_id", "size"),
                                q_med=("q_kgh", "median"), q_max=("q_kgh", "max"),
                                sector=("sector", lambda x: x.mode().iat[0]), country=("country", "first"),
                                place=("place", "first"), first=("t", "min"), last=("t", "max"),
                                europe=("europe", "first")).reset_index()
    d.to_csv(C.WORK / "plumes.csv", index=False)
    s.to_csv(C.WORK / "sources.csv", index=False)
    print(f"plumes {len(d)}, sources {len(s)}, in Europe/Mediterranean: {d.europe.sum()} plumes, {s.europe.sum()} sources")
    return d


def pairs(d):
    """One STAC search per day and 1-degree cell, then match each plume to the scenes that contain it."""
    d = d[d.t >= "2017-03-28"].copy()          # Sentinel-2 L2A archive on Planetary Computer starts 2017
    d["cell"] = d.t.dt.strftime("%Y-%m-%d") + "_" + np.floor(d.lat).astype(int).astype(str) + "_" + \
        np.floor(d.lon).astype(int).astype(str)
    cat = pystac_client.Client.open(C.STAC)
    groups = list(d.groupby("cell"))

    def one(g):
        key, p = g
        day = key.split("_")[0]
        bb = [p.lon.min() - .01, p.lat.min() - .01, p.lon.max() + .01, p.lat.max() + .01]
        for attempt in range(4):
            try:
                its = list(cat.search(collections=[C.S2], bbox=bb, datetime=f"{day}/{day}").items())
                break
            except Exception:
                if attempt == 3:
                    return []
        rows = []
        for it in its:
            geom = shape(it.geometry)
            t2 = pd.Timestamp(it.datetime)
            for _, r in p.iterrows():
                dt = (t2 - r.t).total_seconds() / 3600
                if abs(dt) <= C.MAX_DT_H and geom.contains(Point(r.lon, r.lat)):
                    rows.append((r.plume_id, it.id, round(dt, 2), it.properties.get("eo:cloud_cover"),
                                 it.properties.get("s2:mgrs_tile"), it.properties.get("s2:nodata_pixel_percentage")))
        return rows

    out = []
    with ThreadPoolExecutor(8) as ex:
        for i, rows in enumerate(ex.map(one, groups)):
            out += rows
            if i % 1000 == 0:
                print(f"  {i}/{len(groups)} groups, {len(out)} pairs", flush=True)
    pr = pd.DataFrame(out, columns=["plume_id", "s2_id", "dt_h", "cloud", "tile", "nodata"])
    pr.to_csv(C.WORK / "pairs.csv", index=False)
    print(f"pairs {len(pr)} for {pr.plume_id.nunique()} plumes")


if __name__ == "__main__":
    d = clean()
    if "clean" not in sys.argv:
        pairs(d)
