"""Train a U-Net to find methane plumes in Sentinel-2 (torchenv).

Training uses only synthetic plumes: real plume shapes (Carbon Mapper, train split, resampled to 20 m) are rotated,
shifted, scaled to a random emission rate of 0.2-40 t/h and inserted into plume-free Sentinel-2 chips of the train
split by darkening B11 and B12 with the HITRAN look-up table. Validation uses real plumes of the validation split
(Carbon Mapper within 3 h of Sentinel-2) and plume-free chips of the validation split.

Usage: ENV=torchenv ./run.sh scripts/05_train.py [epochs]
Output: outputs/unet.pt, outputs/train_log.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

torch.set_num_threads(8)
DS = C.WORK / "ds"
LUT = np.load(C.WORK / "ch4_lut.npz")
MASK_PPMM = 1000.0          # pixels above this enhancement count as plume
CROP = 96
CENTRE = 25                 # px (500 m): chip-level score is taken within this radius of the source


# ---------------------------------------------------------------- physics and features
def absorption(dw, amf):
    """dR/R in B11 and B12 for enhancement dw (ppm*m) and air-mass factor amf (scalar)."""
    j = np.clip(np.searchsorted(LUT["amf"], amf) - 1, 0, len(LUT["amf"]) - 2)
    f = (amf - LUT["amf"][j]) / (LUT["amf"][j + 1] - LUT["amf"][j])
    out = []
    for k in ("dr11", "dr12"):
        col = (1 - f) * LUT[k][:, j] + f * LUT[k][:, j + 1]
        out.append(np.interp(dw, LUT["dw_ppmm"], col))
    return out


def amf_of(sza):
    return 1.0 / np.cos(np.radians(np.nan_to_num(sza, nan=40.0))) + 1.0


def mbsp(b12, b11, valid):
    k = (b12[valid] * b11[valid]).sum() / max((b11[valid] ** 2).sum(), 1e-6)
    return (b12 - k * b11) / np.maximum(k * b11, 1e-4)


def features(x):
    """x: uint16 [12, H, W] (reflectance * 10000). Returns float32 [13, H, W]."""
    r = x.astype(np.float32) / 10000.0
    valid = (x[4] > 0) & (x[5] > 0) & (x[10] > 0) & (x[11] > 0)
    r = np.where(valid[None], r, np.nanmedian(np.where(valid[None], r, np.nan), axis=(1, 2), keepdims=True))
    r = np.nan_to_num(r, nan=0.2)
    t11, t12, r11, r12 = r[4], r[5], r[10], r[11]
    mt, mr = mbsp(t12, t11, valid), mbsp(r12, r11, valid)
    f = np.stack([mt - mr, mt, mr,
                  np.log(np.maximum(t12, 1e-4) / np.maximum(r12, 1e-4)),
                  np.log(np.maximum(t11, 1e-4) / np.maximum(r11, 1e-4)),
                  r[0], r[1], r[2], r[3], t11, t12, r11, r12])
    f[:5] = np.clip(f[:5], -0.5, 0.5) * 10
    f[5:] = np.clip(f[5:], 0, 1.5) * 2 - 0.5
    return np.where(valid[None], f, 0).astype(np.float32)


# ---------------------------------------------------------------- data
class Data:
    def __init__(self):
        self.m = pd.read_csv(DS / "meta.csv")
        self.x = np.load(DS / "x.npy", mmap_mode="r")
        self.t = np.load(DS / "truth.npy", mmap_mode="r")
        m = self.m
        self.bg = {s: np.where((m.kind == "background") & (m.split == s) & (m.cloud_frac < 0.05))[0]
                   for s in ("train", "val", "test")}
        sh = np.where((m.kind == "pair") & (m.split == "train") & (m.truth_px >= 15) & m.q_kgh.notna())[0]
        # Carbon Mapper rasters contain some negative (noise) pixels inside the plume mask: clip at zero
        self.shapes = [(np.clip(np.array(self.t[i]), 0, None), float(m.q_kgh[i])) for i in sh]
        print(f"backgrounds {[len(v) for v in self.bg.values()]}, plume shapes {len(self.shapes)}")

    def synthetic(self, rng, split="train", p_plume=0.7):
        i = rng.choice(self.bg[split])
        x = np.array(self.x[i]).astype(np.float32)
        dw = np.zeros((128, 128), np.float32)
        if rng.random() < p_plume:
            s, q0 = self.shapes[rng.integers(len(self.shapes))]
            s = np.rot90(s, rng.integers(4))
            if rng.random() < 0.5:
                s = s[:, ::-1]
            s = np.roll(s, (rng.integers(-15, 16), rng.integers(-15, 16)), axis=(0, 1))
            q = np.exp(rng.uniform(np.log(200), np.log(40000)))
            dw = (s * q / q0).astype(np.float32)
            a11, a12 = absorption(dw, amf_of(self.m.sza[i]))
            x[4] *= 1 + a11
            x[5] *= 1 + a12
        return np.clip(x, 0, 65535).astype(np.uint16), dw

    def batch(self, rng, n, split="train"):
        X, Y = [], []
        for _ in range(n):
            x, dw = self.synthetic(rng, split)
            f = features(x)
            o = rng.integers(0, 128 - CROP + 1, 2) if split == "train" else ((128 - CROP) // 2,) * 2
            X.append(f[:, o[0]:o[0] + CROP, o[1]:o[1] + CROP])
            Y.append(dw[o[0]:o[0] + CROP, o[1]:o[1] + CROP])
        return torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y))


# ---------------------------------------------------------------- model
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin=13, w=24):
        super().__init__()
        c = [w, 2 * w, 4 * w, 8 * w]
        self.e = nn.ModuleList([block(cin, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])])
        self.u = nn.ModuleList([nn.ConvTranspose2d(c[k], c[k - 1], 2, stride=2) for k in (3, 2, 1)])
        self.d = nn.ModuleList([block(2 * c[k - 1], c[k - 1]) for k in (3, 2, 1)])
        self.head = nn.Conv2d(c[0], 2, 1)       # plume logit, log enhancement

    def forward(self, x):
        skips = []
        for k, e in enumerate(self.e):
            x = e(x)
            if k < 3:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for u, d in zip(self.u, self.d):
            x = d(torch.cat([u(x), skips.pop()], 1))
        return self.head(x)


def loss_fn(out, dw):
    dw = dw.clamp(min=0)
    mask = (dw > MASK_PPMM).float()
    bce = F.binary_cross_entropy_with_logits(out[:, 0], mask, pos_weight=torch.tensor(5.0))
    reg = (F.smooth_l1_loss(out[:, 1], torch.log1p(dw / 1000.0), reduction="none") * mask).sum() / mask.sum().clamp(min=1)
    return bce + 0.5 * reg


# ---------------------------------------------------------------- chip-level evaluation
def centre_score(prob):
    """Largest plume probability within CENTRE px of the chip centre, after a 3x3 mean (suppresses single pixels)."""
    p = F.avg_pool2d(prob[:, None], 3, stride=1, padding=1)[:, 0]
    h = p.shape[-1]
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(h), indexing="ij")
    ring = ((yy - h / 2) ** 2 + (xx - h / 2) ** 2) <= CENTRE ** 2
    return p[:, ring].amax(1)


@torch.no_grad()
def predict(model, X, bs=32):
    model.eval()
    out = [model(X[i:i + bs]) for i in range(0, len(X), bs)]
    return torch.cat(out)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    r = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def validation_set(data, split="val", n_bg=300):
    m = data.m
    idx = np.where((m.kind == "pair") & (m.split == split) & (m.cloud_frac < 0.05))[0]
    rng = np.random.default_rng(1)
    bg = rng.choice(data.bg[split], min(n_bg, len(data.bg[split])), replace=False)
    X = torch.from_numpy(np.stack([features(np.array(data.x[i])) for i in np.r_[idx, bg]]))
    return X, idx, bg


def main(epochs=25, steps=300, bs=16):
    data = Data()
    rng = np.random.default_rng(0)
    model = UNet()
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * steps)
    Xv, iv, bv = validation_set(data)
    qv = data.m.q_kgh.to_numpy()[iv]
    big = qv >= 2000
    print(f"validation: {len(iv)} real plumes ({big.sum()} >= 2 t/h), {len(bv)} backgrounds")
    log, best = [], -1
    for ep in range(epochs):
        model.train()
        t0, tl = time.time(), 0.0
        for _ in range(steps):
            X, Y = data.batch(rng, bs)
            opt.zero_grad()
            ls = loss_fn(model(X), Y)
            ls.backward()
            opt.step()
            sched.step()
            tl += ls.item()
        s = centre_score(torch.sigmoid(predict(model, Xv)[:, 0])).numpy()
        sp, sb = s[:len(iv)], s[len(iv):]
        a_big, a_all = auc(sp[big], sb), auc(sp, sb)
        thr = np.quantile(sb, 0.95)
        pod = (sp[big] > thr).mean()
        log.append(dict(epoch=ep, loss=tl / steps, auc_big=a_big, auc_all=a_all, pod_big_far5=pod, sec=time.time() - t0))
        print(f"ep {ep:2d} loss {tl / steps:.3f}  AUC >=2t/h {a_big:.3f}  all {a_all:.3f}  POD>=2t/h@FAR5% {pod:.2f}  "
              f"{time.time() - t0:.0f}s", flush=True)
        if a_big > best:
            best = a_big
            torch.save(model.state_dict(), C.OUT / "unet.pt")
        pd.DataFrame(log).to_csv(C.OUT / "train_log.csv", index=False)
    print(f"best validation AUC (>= 2 t/h): {best:.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
