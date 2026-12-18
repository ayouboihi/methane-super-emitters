"""Detectability of European/Mediterranean methane sources with Sentinel-2 (torchenv).

For each source (Carbon Mapper, Europe box) up to 12 clear scenes 2017-2026: scene noise sigma, noise stratum, U-Net
detections with the stratum's 5 %-false-alarm threshold. The source's median noise decides which detection limit
applies (outputs/noise_strata.csv); a source counts as monitorable if its emission (Carbon Mapper median and maximum)
is above that limit.

Output: outputs/europe_chips.csv, outputs/europe_sources.csv
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


T = load("train", "05_train.py")
C = T.C
CHIPS = C.WORK / "chips" / "europe"
yy, xx = np.mgrid[:128, :128]
OUT_DISC = ((yy - 64) ** 2 + (xx - 64) ** 2) > (T.CENTRE + 5) ** 2
STRATA = ["low", "mid", "high"]


def sigma(f):
    v = f[0][OUT_DISC & (f[0] != 0)]
    return 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) > 100 else np.nan


def stratum(s, edges):
    return None if not np.isfinite(s) else STRATA[int(np.searchsorted(edges, s))]


def main():
    st = json.loads((C.OUT / "strata.json").read_text())
    ns = pd.read_csv(C.OUT / "noise_strata.csv").set_index("stratum")
    idx = pd.read_csv(C.WORK / "chips" / "europe.csv").drop_duplicates("id")
    idx = idx[idx.cloud_frac < 0.05].reset_index(drop=True)
    model = T.UNet()
    model.load_state_dict(torch.load(C.OUT / "unet.pt"))
    s_all, g_all = [], []
    for k in range(0, len(idx), 64):
        xs = []
        for cid in idx.id[k:k + 64]:
            z = np.load(CHIPS / f"{cid}.npz")
            xs.append(np.concatenate([z["tgt"], z["ref"]]))
        f = np.stack([T.features(x) for x in xs])
        with torch.no_grad():
            p = torch.sigmoid(T.predict(model, torch.from_numpy(f))[:, 0])
        s_all += list(T.centre_score(p).numpy())
        g_all += [sigma(g) for g in f]
    idx["s_unet"], idx["sigma"] = s_all, g_all
    idx["stratum"] = [stratum(s, st["edges"]) for s in idx.sigma]
    idx["det"] = [bool(s > st["thr"][g]) if g else False for s, g in zip(idx.s_unet, idx.stratum)]
    idx.to_csv(C.OUT / "europe_chips.csv", index=False)

    src = pd.read_csv(C.WORK / "sources.csv")
    src = src[src.europe]
    g = idx.groupby("source").agg(n_scenes=("id", "size"), sigma=("sigma", "median"), n_det=("det", "sum"))
    out = src.merge(g, left_on="source", right_index=True, how="left")
    out["stratum"] = [stratum(s, st["edges"]) if pd.notna(s) else None for s in out.sigma]
    out["syn_q50"] = out.stratum.map(ns.syn_q50)
    out["real_q50"] = out.stratum.map(ns.real_q50)
    out["expected_false"] = 0.05 * out.n_scenes
    out["monitorable_optimistic"] = out.q_max >= out.syn_q50       # largest seen plume above the synthetic limit
    out["monitorable_realistic"] = out.q_med >= out.real_q50       # typical plume above the observed limit
    out.to_csv(C.OUT / "europe_sources.csv", index=False)

    ok = out[out.stratum.notna()]
    print(f"sources with scenes: {len(ok)} of {len(out)}; chips {len(idx)}")
    print("strata:", ok.stratum.value_counts().to_dict())
    print(f"detections {int(ok.n_det.sum())} in {int(ok.n_scenes.sum())} scenes (expected false {ok.expected_false.sum():.0f})")
    for c in ("monitorable_optimistic", "monitorable_realistic"):
        w = ok.q_med.fillna(0)
        print(f"{c}: {ok[c].mean():.1%} of sources, {w[ok[c]].sum() / w.sum():.1%} of emissions")
    print(ok.groupby("country").agg(n=("source", "size"), sigma=("sigma", "median"),
                                     opt=("monitorable_optimistic", "sum")).sort_values("n", ascending=False).head(12))
    print(ok.groupby("sector").agg(n=("source", "size"), sigma=("sigma", "median"), opt=("monitorable_optimistic", "sum")))


if __name__ == "__main__":
    main()
