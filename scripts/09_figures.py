"""Paper figures (static PNG, torchenv). Colours: reference data-viz palette (categorical slots in fixed order).
FIG_OUT / FIG_DPI env vars as in the earlier projects.
fig1  coincident Carbon Mapper / Sentinel-2 plumes worldwide and the study region
fig2  examples: target scene, multi-band multi-pass signal, U-Net probability, Carbon Mapper plume outline
fig3  probability of detection against emission rate per scene-noise stratum: synthetic and real plumes
fig4  scene noise: global backgrounds, real plume scenes, European sources; median noise by country
fig5  European sources: emission against the detection limit that their scene noise allows (needs 08_europe.py)
"""
import importlib.util
import json
import sys
import os
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
E = load("ev", "06_evaluate.py")
C = T.C
FIG = Path(os.environ.get("FIG_OUT", C.OUT)); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"savefig.dpi": int(os.environ.get("FIG_DPI", 150)), "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "font.family": "DejaVu Sans"})
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID, LAND = "#191919", "#666666", "#e6e6e6", "#ececec"
STRATA = ["low", "mid", "high"]
ST_COL = dict(zip(STRATA, S[:3]))
ST_NAME = {"low": "low noise", "mid": "medium noise", "high": "high noise"}
SECTOR_COL = {"oil_gas": S[0], "waste": S[1], "coal": S[2]}


def world():
    return gpd.read_file(C.RAW / "ne" / "ne_10m_admin_0_countries", columns=["ADMIN"])


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def curve(q50, q90, q):
    k = np.log(9) / (np.log10(q90) - np.log10(q50))
    return 1 / (1 + np.exp(-k * (np.log10(q) - np.log10(q50))))


def binned(q, hit, edges):
    b = np.digitize(q, edges) - 1
    c, p, n = [], [], []
    for i in range(len(edges) - 1):
        s = b == i
        if s.sum() >= 5:
            c.append(np.sqrt(edges[i] * edges[i + 1])); p.append(hit[s].mean()); n.append(s.sum())
    return np.array(c), np.array(p), np.array(n)


def fig1():
    ev = pd.read_csv(C.OUT / "eval_chips.csv")
    m = pd.read_csv(C.WORK / "ds" / "meta.csv")
    m = m[m.kind == "pair"]
    w = world()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w.plot(ax=ax, color=LAND, edgecolor="white", lw=0.3)
    for sec, col in SECTOR_COL.items():
        a = m[m.sector == sec]
        ax.scatter(a.lon, a.lat, s=8, color=col, edgecolor="white", lw=0.3, label=f"{sec.replace('_', ' & ')} ({len(a):,})", zorder=3)
    a = m[~m.sector.isin(SECTOR_COL)]
    ax.scatter(a.lon, a.lat, s=8, color="#9c9c9c", edgecolor="white", lw=0.3, label=f"other ({len(a):,})", zorder=3)
    x0, y0, x1, y1 = C.EUROPE
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=TXT, lw=0.8, ls="--")
    ax.text(x0 + 1, y1 + 1.5, "study region (never used for training)", fontsize=8, color=TXT)
    ax.set_xlim(-170, 180); ax.set_ylim(-58, 80); ax.set_axis_off()
    ax.legend(loc="lower left", frameon=False, fontsize=8, title=f"{len(m):,} plumes with a Sentinel-2 scene within 3 h",
              title_fontsize=8, alignment="left")
    save(fig, "fig1_pairs_map")


def fig2():
    ev = pd.read_csv(C.OUT / "eval_chips.csv")
    m = pd.read_csv(C.WORK / "ds" / "meta.csv")
    pos = pd.Series(np.arange(len(m)), index=m.id)
    d = T.Data()
    pl = ev[ev.set.isin(["test", "europe", "val"]) & (ev.truth_px < 8000) & (ev.truth_px > 30) & ev.q_kgh.notna()]
    model = T.UNet(); model.load_state_dict(torch.load(C.OUT / "unet.pt"))

    def on_plume(row):
        """U-Net probability inside the Carbon Mapper plume (dilated 5 px) is the chip maximum: a true hit."""
        from scipy.ndimage import binary_dilation
        i = int(pos[row.id]); f = T.features(np.array(d.x[i]))
        with torch.no_grad():
            p = torch.sigmoid(T.predict(model, torch.from_numpy(f[None]))[:, 0])[0].numpy()
        msk = binary_dilation(np.array(d.t[i]) > 500, iterations=5)
        return p[msk].max() >= 0.9 * p.max()

    def first_hit(df):
        for _, r in df.sort_values("q_kgh", ascending=False).iterrows():
            if on_plume(r):
                return r
        return df.sort_values("q_kgh").iloc[-1]
    wl = pl[(pl.sector == "waste") & pl.q_kgh.between(800, 1300)].sort_values("sigma")
    picks = [
        ("flagged, low noise", first_hit(pl[pl.det_strat & (pl.stratum == "low")])),
        ("flagged, study region", first_hit(pl[pl.det_strat & (pl.set == "europe")])),
        ("missed, high noise", pl[~pl.det_strat & (pl.stratum == "high")].sort_values("q_kgh").iloc[-1]),
        ("typical landfill", wl.iloc[len(wl) // 2]),
    ]
    fig, axs = plt.subplots(len(picks), 3, figsize=(7.2, 2.5 * len(picks)))
    for r, (title, row) in enumerate(picks):
        i = int(pos[row.id])
        x = np.array(d.x[i]); t = np.array(d.t[i])
        f = T.features(x)
        with torch.no_grad():
            p = torch.sigmoid(T.predict(model, torch.from_numpy(f[None]))[:, 0])[0].numpy()
        rgb = np.stack([x[2], x[1], x[0]], -1).astype(float) / 10000
        rgb = np.clip(rgb / np.percentile(rgb, 98), 0, 1)
        mb = -f[0] / 10 * 100                      # -MBMP in % (features store MBMP x 10)
        lim = np.nanpercentile(np.abs(mb), 98)
        for c, (img, kw) in enumerate([(rgb, {}), (mb, dict(cmap="RdBu_r", vmin=-lim, vmax=lim)),
                                       (p, dict(cmap="magma", vmin=0, vmax=1))]):
            ax = axs[r, c]
            ax.imshow(img, **kw)
            ax.contour(t > 500, levels=[0.5], colors=["#00b894"], linewidths=0.9)
            ax.add_patch(plt.Circle((64, 64), T.CENTRE, fill=False, color="white", lw=0.6, ls=":"))
            ax.set_xticks([]); ax.set_yticks([])
        axs[r, 0].set_ylabel(f"{title}\n{row.country}, {row.sector.replace('_', ' & ')}\n{row.q_kgh / 1000:.1f} t/h", fontsize=8)
        axs[r, 1].set_title(f"σ = {row.sigma:.1f} %" if r else f"−MBMP (%), σ = {row.sigma:.1f} %", fontsize=8)
        axs[r, 2].set_title(f"score {row.s_unet:.2f}" if r else f"U-Net probability, score {row.s_unet:.2f}", fontsize=8)
    axs[0, 0].set_title("Sentinel-2 true colour", fontsize=8)
    fig.text(0.01, 0.005, "Green: Carbon Mapper plume (> 500 ppm·m) 0-3 h apart; dotted: 500 m search radius. Each chip 2.56 km.",
             fontsize=7, color=TXT2)
    fig.tight_layout()
    save(fig, "fig2_examples")


def fig3():
    syn = pd.read_csv(C.OUT / "synthetic_control.csv")
    ev = pd.read_csv(C.OUT / "eval_chips.csv")
    real = ev[ev.set.isin(["test", "europe"]) & (ev.q_kgh > 0)]
    ns = pd.read_csv(C.OUT / "noise_strata.csv").set_index("stratum")
    qq = np.geomspace(200, 1e5, 200)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, df, qc, hc, title, edges in [
            (axs[0], syn, "q", "det", "a  Synthetic plumes on test scenes", np.geomspace(300, 80000, 10)),
            (axs[1], real, "q_kgh", "det_strat", "b  Real coincident plumes, 90 % intervals", np.array([100, 500, 1000, 2000, 5000, 1e5]))]:
        for st in STRATA:
            a = df[df.stratum == st]
            c, p, n = binned(a[qc].to_numpy(), a[hc].to_numpy().astype(float), edges)
            if df is real:                          # few large plumes: 90 % Wilson intervals instead of a fitted curve
                z = 1.645; mid = (p + z**2 / (2 * n)) / (1 + z**2 / n)
                half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
                c = c * {"low": 0.88, "mid": 1.0, "high": 1.14}[st]
                ax.vlines(c, mid - half, mid + half, color=ST_COL[st], lw=1.5)
                ax.plot(c, p, "o", ms=6, color=ST_COL[st], mec="white", mew=1, zorder=3,
                        label=f"{ST_NAME[st]}: {ns.real_hits_ge5t[st]} of {ns.n_real_ge5t[st]} plumes ≥ 5 t/h flagged")
                continue
            ax.plot(c, p, "o", ms=6, color=ST_COL[st], mec="white", mew=1, zorder=3)
            q50, q90 = E.logistic_fit(a[qc].to_numpy(), a[hc].to_numpy().astype(float))
            if np.isfinite(q90) and q50 < 1e6:
                ax.plot(qq, curve(q50, q90, qq), color=ST_COL[st], lw=2)
            lab = f"{ST_NAME[st]}: 50 % at {q50 / 1000:.0f} t/h" if q50 < 1e6 else f"{ST_NAME[st]}: not reached"
            ax.plot([], [], "o-", color=ST_COL[st], label=lab)
        ax.axhline(0.05, color=TXT2, lw=0.8, ls="--")
        ax.text(95000, 0.015, "false-alarm rate 5 %", fontsize=7, color=TXT2, ha="right")
        ax.set_xscale("log"); ax.set_xlim(200, 1e5); ax.set_ylim(0, 1)
        ax.set_xticks([300, 1000, 3000, 10000, 30000, 100000]); ax.set_xticklabels(["0.3", "1", "3", "10", "30", "100"])
        ax.set_xlabel("emission rate (t/h)"); ax.set_title(title, loc="left", fontsize=9)
        ax.grid(color=GRID, lw=0.5); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    axs[0].set_ylabel("probability of detection")
    save(fig, "fig3_detection_limit")


def fig4():
    ev = pd.read_csv(C.OUT / "eval_chips.csv")
    edges = json.loads((C.OUT / "strata.json").read_text())["edges"]
    groups = [("plume-free scenes, global", ev[ev.set.isin(["val_bg", "test_bg"])].sigma, S[0]),
              ("real plume scenes, global", ev[ev.set.isin(["val", "test"])].sigma, S[1])]
    eu = C.OUT / "europe_chips.csv"
    if eu.exists():
        groups.append(("European / Mediterranean sources", pd.read_csv(eu).sigma, S[2]))
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.55))
    ax = axs[0]
    for name, s, col in groups:
        s = np.sort(s.dropna())
        ax.plot(s, np.arange(1, len(s) + 1) / len(s), color=col, lw=2, label=f"{name} (median {np.median(s):.1f} %)")
    for e_ in edges:
        ax.axvline(e_, color=TXT2, lw=0.7, ls=":")
    ax.text(edges[0] / 2, 1.01, "low", ha="center", fontsize=7, color=TXT2)
    ax.text(np.mean(edges), 1.01, "medium", ha="center", fontsize=7, color=TXT2)
    ax.text(edges[1] * 1.5, 1.01, "high", ha="center", fontsize=7, color=TXT2)
    ax.set_xlim(0, 12); ax.set_ylim(0, 1); ax.grid(color=GRID, lw=0.5)
    ax.set_xlabel("scene noise σ (robust sd of the multi-band multi-pass signal, %)"); ax.set_ylabel("share of scenes")
    ax.set_title("a  Scene noise", loc="left", fontsize=9, pad=12); ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax = axs[1]
    pl = ev[ev.set.isin(["val", "test", "europe"])].copy()
    if eu.exists():
        pl = pd.concat([pl[["country", "sigma", "europe"]], pd.read_csv(eu).assign(europe=True)[["country", "sigma", "europe"]]])
    g = pl.groupby("country").agg(s=("sigma", "median"), n=("sigma", "size"), eu=("europe", "max"))
    g = g[g.n >= 15].sort_values("s")
    ax.barh(range(len(g)), g.s, color=[S[2] if e else "#c4c4c4" for e in g.eu], height=0.7)
    ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index, fontsize=7)
    for e_ in edges:
        ax.axvline(e_, color=TXT2, lw=0.7, ls=":")
    ax.set_xlabel("median σ (%)"); ax.set_title("b  Median scene noise by country (≥ 15 scenes)", loc="left", fontsize=9)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=S[2], label="study region"), Patch(color="#c4c4c4", label="elsewhere")],
              frameon=False, fontsize=7.5, loc="lower right")
    save(fig, "fig4_scene_noise")


def fig5():
    p = C.OUT / "europe_sources.csv"
    if not p.exists():
        return
    s = pd.read_csv(p).dropna(subset=["stratum"])
    ns = pd.read_csv(C.OUT / "noise_strata.csv").set_index("stratum")
    w = world()
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    w.plot(ax=ax, color=LAND, edgecolor="white", lw=0.4)
    for st in STRATA:
        a = s[s.stratum == st]
        ax.scatter(a.lon, a.lat, s=np.clip(a.q_med / 60, 6, 120), color=ST_COL[st], edgecolor="white", lw=0.4,
                   label=f"{ST_NAME[st]} ({len(a)})", zorder=3)
    x0, y0, x1, y1 = C.EUROPE
    ax.set_xlim(x0, x1); ax.set_ylim(y0 - 1, 62); ax.set_axis_off()
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", title="source scene noise (size: median emission)", title_fontsize=7.5)
    ax.set_title("a  European and Mediterranean sources", loc="left", fontsize=9)
    ax = axs[1]
    for st in STRATA:
        a = s[s.stratum == st]
        ax.scatter(a.sigma, a.q_med / 1000, s=14, color=ST_COL[st], edgecolor="white", lw=0.4, zorder=3)
        ax.scatter(a.sigma, a.q_max / 1000, s=8, marker="_", color=ST_COL[st], zorder=2)
    lo, hi = 0, 16
    for st, (a_, b_) in zip(STRATA, [(0, ns.sigma_lo["mid"]), (ns.sigma_lo["mid"], ns.sigma_lo["high"]), (ns.sigma_lo["high"], hi)]):
        q = ns.syn_q50[st] / 1000
        if q < 1000:
            ax.plot([a_, b_], [q, q], color=TXT, lw=1.5)
            ax.text(b_, q * 1.12, f"{q:.0f} t/h", fontsize=7, ha="right", color=TXT)
        else:
            ax.annotate("limit not reached up to 80 t/h", (np.mean([a_, min(b_, hi)]), 0.12), fontsize=7, ha="center", color=TXT)
    ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(0.1, 100)
    ax.set_xlabel("scene noise σ (%)"); ax.set_ylabel("emission rate (t/h)")
    ax.set_title("b  Emission against the detection limit", loc="left", fontsize=9)
    ax.grid(color=GRID, lw=0.5)
    ax.plot([], [], "o", color=TXT2, label="median plume"); ax.plot([], [], "_", color=TXT2, label="largest plume")
    ax.plot([], [], color=TXT, label="50 % detection, synthetic")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    save(fig, "fig5_europe")


if __name__ == "__main__":
    for f in [globals()[n] for n in (sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5"])]:
        f()
