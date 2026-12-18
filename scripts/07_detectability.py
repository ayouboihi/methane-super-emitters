"""Detection limit as a function of scene noise (torchenv).

Scene noise sigma = robust sd (1.4826 * MAD) of the MBMP signal outside the centre disc. Chips are put into three
noise strata (terciles of validation backgrounds); each stratum gets its own threshold for a 5 % false-alarm rate.
Synthetic plumes (test-split shapes, emission log-uniform 0.3-80 t/h) on test backgrounds give the theoretical
detection limit per stratum, real plumes (test + Europe) the observed one, with 90 % bootstrap intervals.
Sigma is in per cent of the band ratio; feature 0 stores the MBMP fraction x 10, hence the factor 10 below.

Outputs: outputs/noise_strata.csv, outputs/synthetic_control.csv, noise columns in outputs/eval_chips.csv
"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
T = load("train", "05_train.py"); E = load("ev", "06_evaluate.py")
d = T.Data(); m = d.m
model = T.UNet(); model.load_state_dict(torch.load(T.C.OUT / "unet.pt"))
yy, xx = np.mgrid[:128, :128]; out_disc = ((yy - 64) ** 2 + (xx - 64) ** 2) > (T.CENTRE + 5) ** 2
def sigma(f):
    v = f[0][out_disc & (f[0] != 0)]
    return 10 * 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) > 100 else np.nan      # per cent
def score(xs):
    f = np.stack([T.features(x) for x in xs])
    with torch.no_grad():
        p = torch.sigmoid(T.predict(model, torch.from_numpy(f))[:, 0])
    return T.centre_score(p).numpy(), np.array([sigma(g) for g in f])
ev = pd.read_csv(T.C.OUT / "eval_chips.csv")
# noise for every evaluated chip
pos = pd.Series(np.arange(len(m)), index=m.id)
ev["i"] = pos.loc[ev.id].to_numpy()
sig = []
for k in range(0, len(ev), 64):
    f = np.stack([T.features(np.array(d.x[i])) for i in ev.i[k:k + 64]])
    sig += [sigma(g) for g in f]
ev["sigma"] = sig
# strata from validation backgrounds
edges = np.quantile(ev.loc[ev.set == "val_bg", "sigma"].dropna(), [0, 1/3, 2/3, 1]); edges[0], edges[-1] = 0, np.inf
ev["stratum"] = pd.cut(ev.sigma, edges, labels=["low", "mid", "high"])
thr = ev[ev.set == "val_bg"].groupby("stratum", observed=True).s_unet.quantile(0.95)
ev["det_strat"] = ev.s_unet > ev.stratum.map(thr).astype(float)
print("edges", edges.round(4), "thr", thr.round(3).to_dict())
import json; (T.C.OUT / "strata.json").write_text(json.dumps(dict(edges=[float(x) for x in edges[1:-1]], thr={k: float(v) for k, v in thr.items()})))
print("FAR test_bg by stratum", ev[ev.set == "test_bg"].groupby("stratum", observed=True).det_strat.mean().round(3).to_dict())
# synthetic control with continuous q, stratum-specific thresholds
sh = np.where((m.kind == "pair") & (m.split == "test") & (m.truth_px >= 15) & m.q_kgh.notna() & (m.truth_px < 8000))[0]
shapes = [(np.clip(np.array(d.t[i]), 0, None), float(m.q_kgh[i])) for i in sh]
rng = np.random.default_rng(2); bg = d.bg["test"]; rows = []
for b in range(25):
    xs, qs = [], []
    for k in range(64):
        i = rng.choice(bg); x = np.array(d.x[i]).astype(np.float32)
        s, q0 = shapes[rng.integers(len(shapes))]
        s = np.roll(np.rot90(s, rng.integers(4)), (rng.integers(-15, 16), rng.integers(-15, 16)), axis=(0, 1))
        q = np.exp(rng.uniform(np.log(300), np.log(80000)))
        a11, a12 = T.absorption((s * q / q0).astype(np.float32), T.amf_of(m.sza[i]))
        x[4] *= 1 + a11; x[5] *= 1 + a12
        xs.append(np.clip(x, 0, 65535).astype(np.uint16)); qs.append(q)
    su, sg = score(xs)
    rows += [dict(q=q, s=s_, sigma=g) for q, s_, g in zip(qs, su, sg)]
syn = pd.DataFrame(rows)
syn["stratum"] = pd.cut(syn.sigma, edges, labels=["low", "mid", "high"])
syn["det"] = syn.s > syn.stratum.map(thr).astype(float)
def boot(q, hit, n=500):
    """90 % bootstrap interval of q50; inf where a resample gives no limit below 1,000 t/h."""
    g = np.random.default_rng(3); out = []
    for _ in range(n):
        i = g.integers(len(q), size=len(q)); v, v90 = E.logistic_fit(q[i], hit[i]); out.append(v if v < 1e6 and np.isfinite(v90) else np.inf)
    return np.quantile(out, [.05, .95], method="nearest")
res = []
for st in ["low", "mid", "high"]:
    a = syn[syn.stratum == st]; q50, q90 = E.logistic_fit(a.q.to_numpy(), a.det.to_numpy().astype(float))
    r = ev[(ev.set.isin(["test", "europe"])) & (ev.stratum == st) & (ev.q_kgh > 0)]
    rq50, rq90 = E.logistic_fit(r.q_kgh.to_numpy(), r.det_strat.to_numpy().astype(float))
    slo, shi = boot(a.q.to_numpy(), a.det.to_numpy().astype(float)); rlo, rhi = boot(r.q_kgh.to_numpy(), r.det_strat.to_numpy().astype(float))
    res.append(dict(stratum=st, sigma_lo=edges[["low", "mid", "high"].index(st)], n_syn=len(a), syn_q50=q50, syn_q90=q90,
                    n_real=len(r), real_q50=rq50, real_pod_ge5t=r[r.q_kgh >= 5000].det_strat.mean(), n_real_ge5t=(r.q_kgh >= 5000).sum(),
                    syn_q50_lo=slo, syn_q50_hi=shi, real_q50_lo=rlo, real_q50_hi=rhi, real_hits_ge5t=int(r[r.q_kgh >= 5000].det_strat.sum()),
                    real_pod_lt1t=r[r.q_kgh < 1000].det_strat.mean()))
res = pd.DataFrame(res); print(res.round(3).to_string())
res.to_csv(T.C.OUT / "noise_strata.csv", index=False); syn.to_csv(T.C.OUT / "synthetic_control.csv", index=False)
ev.drop(columns=["i"]).to_csv(T.C.OUT / "eval_chips.csv", index=False)
eu = ev[ev.set == "europe"]
print("europe sources by stratum", eu.stratum.value_counts().to_dict(), "median sigma eu", eu.sigma.median().round(4),
      "val_bg", ev[ev.set == "val_bg"].sigma.median().round(4))
print(ev[ev.set.isin(["test","val","europe"])].groupby("country").sigma.median().sort_values().round(4).head(12).to_dict())
