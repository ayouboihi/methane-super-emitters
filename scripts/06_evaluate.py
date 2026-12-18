"""Evaluate the U-Net and the classic multi-band multi-pass (MBMP) method on real plumes (torchenv).

* Detection threshold: chosen on plume-free chips of the validation split for a 5 % false-alarm rate.
* Probability of detection (POD) on real plumes of the test split and of Europe, by emission rate; a logistic fit
  of POD against log emission gives the rates detected 50 % and 90 % of the time (the detection limit).
* Emission rate from the integrated mass enhancement, Q = U_eff * IME / L, with U_eff = a * U10 + b fitted on
  detected validation plumes (U10 from the Carbon Mapper record), compared with Carbon Mapper on the test split.

Outputs: outputs/eval_chips.csv, outputs/detection_limit.csv, outputs/emission_check.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import label
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train", ROOT / "scripts" / "05_train.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
C = T.C
KG_PER_PPMM_M2 = 2.46e15 * 1e4 / 6.022e23 * 0.01604     # kg CH4 per m2 for 1 ppm*m
PIX_M2 = C.PIX ** 2


def scores(model, data, idx):
    feats = np.stack([T.features(np.array(data.x[i])) for i in idx])
    X = torch.from_numpy(feats)
    out = T.predict(model, X)
    prob = torch.sigmoid(out[:, 0])
    dw = torch.expm1(out[:, 1].clamp(max=6)) * 1000.0
    s_unet = T.centre_score(prob).numpy()
    s_mbmp = T.centre_score(torch.from_numpy(np.clip(-feats[:, 0] / 10, 0, None) * 20)).numpy()   # -MBMP, %
    return s_unet, s_mbmp, prob.numpy(), dw.numpy()


def ime(prob, dw, thr=0.5):
    """Mass (kg) and length (m) of the plume component touching the centre disc."""
    lab, _ = label(prob > thr)
    h = prob.shape[0]
    yy, xx = np.mgrid[:h, :h]
    disc = ((yy - h / 2) ** 2 + (xx - h / 2) ** 2) <= T.CENTRE ** 2
    ids = np.unique(lab[disc & (lab > 0)])
    if len(ids) == 0:
        return 0.0, 0.0
    m = np.isin(lab, ids)
    mass = (np.clip(dw[m], 0, None) * KG_PER_PPMM_M2 * PIX_M2).sum()
    return mass, np.sqrt(m.sum() * PIX_M2)


def logistic_fit(q, hit):
    lq = np.log10(q)

    def nll(p):
        z = np.clip(p[1] * (lq - p[0]), -30, 30)
        pr = np.clip(1 / (1 + np.exp(-z)), 1e-6, 1 - 1e-6)
        return -(hit * np.log(pr) + (1 - hit) * np.log(1 - pr)).sum()
    p = minimize(nll, [3.3, 3.0], method="Nelder-Mead").x
    q50 = 10 ** p[0]
    q90 = 10 ** (p[0] + np.log(9) / p[1]) if p[1] > 0 else np.inf
    return q50, q90


def main():
    data = T.Data()
    m = data.m
    model = T.UNet()
    model.load_state_dict(torch.load(C.OUT / "unet.pt"))
    clear = m.cloud_frac < 0.05
    sel = {
        "val_bg": np.where((m.kind == "background") & (m.split == "val") & clear)[0],
        "test_bg": np.where((m.kind == "background") & (m.split == "test") & clear)[0],
        "val": np.where((m.kind == "pair") & (m.split == "val") & clear)[0],
        "test": np.where((m.kind == "pair") & (m.split == "test") & clear)[0],
        "europe": np.where((m.kind == "pair") & (m.split == "europe") & clear)[0],
    }
    rows, P = [], {}
    for name, idx in sel.items():
        su, sm, prob, dw = scores(model, data, idx)
        for k, i in enumerate(idx):
            mass, L = ime(prob[k], dw[k])
            rows.append(dict(i=i, set=name, s_unet=su[k], s_mbmp=sm[k], mass_kg=mass, L_m=L))
        print(f"{name}: {len(idx)} chips", flush=True)
    e = pd.DataFrame(rows).merge(m, left_on="i", right_index=True)
    e["b12"] = [np.array(data.x[i, 5]).mean() / 10000 for i in e.i]
    thr = {s: np.quantile(e.loc[e.set == "val_bg", f"s_{s}"], 0.95) for s in ("unet", "mbmp")}
    for s in thr:
        e[f"det_{s}"] = e[f"s_{s}"] > thr[s]
    print("false alarms on test backgrounds:", {s: round(e.loc[e.set == "test_bg", f"det_{s}"].mean(), 3) for s in thr})

    # detection limit
    out = []
    for name in ("test", "europe", "val"):
        x = e[(e.set == name) & e.q_kgh.notna() & (e.q_kgh > 0)]
        for s in thr:
            q50, q90 = logistic_fit(x.q_kgh.to_numpy(), x[f"det_{s}"].to_numpy().astype(float))
            r = dict(set=name, method=s, n=len(x), q50_kgh=q50, q90_kgh=q90)
            for lo, hi in [(0, 500), (500, 1000), (1000, 2000), (2000, 5000), (5000, 1e9)]:
                b = x[(x.q_kgh >= lo) & (x.q_kgh < hi)]
                r[f"pod_{int(lo)}_{int(min(hi, 99999))}"] = b[f"det_{s}"].mean() if len(b) else np.nan
                r[f"n_{int(lo)}_{int(min(hi, 99999))}"] = len(b)
            out.append(r)
    dl = pd.DataFrame(out)
    dl.to_csv(C.OUT / "detection_limit.csv", index=False)
    print(dl.round(2).to_string())

    # emission rates: calibrate U_eff = a*U10 + b on detected validation plumes
    def q_est(df, a, b):
        return (a * df.wind + b) * df.mass_kg / df.L_m.clip(lower=1) * 3600
    v = e[(e.set == "val") & e.det_unet & (e.mass_kg > 0) & e.wind.notna()]
    res = minimize(lambda p: np.mean((np.log(q_est(v, *p).clip(lower=1)) - np.log(v.q_kgh)) ** 2), [0.33, 0.45],
                   method="Nelder-Mead")
    a, b = res.x
    e["q_s2"] = np.where(e.mass_kg > 0, q_est(e, a, b), np.nan)
    ec = []
    for name in ("test", "europe"):
        x = e[(e.set == name) & e.det_unet & e.q_s2.notna() & e.q_kgh.notna()]
        if len(x) > 2:
            lr = np.log10(x.q_s2 / x.q_kgh)
            ec.append(dict(set=name, n=len(x), a=a, b=b, r_log=np.corrcoef(np.log10(x.q_s2), np.log10(x.q_kgh))[0, 1],
                           median_ratio=10 ** lr.median(), iqr_ratio_lo=10 ** lr.quantile(.25), iqr_ratio_hi=10 ** lr.quantile(.75)))
    ec = pd.DataFrame(ec)
    ec.to_csv(C.OUT / "emission_check.csv", index=False)
    print(ec.round(3).to_string())
    e.drop(columns=["i"]).to_csv(C.OUT / "eval_chips.csv", index=False)


if __name__ == "__main__":
    main()
