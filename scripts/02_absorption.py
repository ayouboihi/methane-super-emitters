"""Methane absorption in Sentinel-2 B11 and B12 as a function of the plume column enhancement.

Cross-sections from the HITRAN CH4 line list (Voigt, 1 atm, 288 K) are weighted with a Gaussian approximation of
the Sentinel-2A spectral response. The relative change of reflectance in a band is

    dR/R = SUM srf * exp(-sigma * (W0 + dW) * amf) / SUM srf * exp(-sigma * W0 * amf) - 1

with W0 the background CH4 column (1.9 ppm over the whole atmosphere), dW the plume enhancement and amf the air-mass
factor 1/cos(sza) + 1/cos(vza). Columns are in ppm*m (1 ppm*m = 2.46e15 molecules cm-2 at 298 K and 1 atm).

Output: data/work/ch4_lut.npz  (dw_ppmm, amf, dr11, dr12)
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

PPMM = 2.46e15                        # molecules cm-2 per ppm*m
W0 = 1.9e-6 * 2.15e25 / PPMM          # background CH4 column, ppm*m (dry-air column 2.15e25 cm-2)
BANDS = {"B11": (1613.7, 90.8), "B12": (2202.4, 175.6)}   # S2A centre and FWHM, nm


def main():
    os.chdir(C.RAW / "hitran")
    import hapi
    hapi.db_begin(".")
    nu, sigma = hapi.absorptionCoefficient_Voigt(SourceTables="CH4", Environment={"p": 1.0, "T": 288.0},
                                                 WavenumberStep=0.02, WavenumberWing=25.0, HITRAN_units=True)
    lam = 1e7 / nu                    # nm
    dw = np.r_[0, np.geomspace(50, 60000, 120)]
    amf = np.linspace(2.0, 5.0, 13)
    out = {"dw_ppmm": dw, "amf": amf}
    for b, (c, fwhm) in BANDS.items():
        srf = np.exp(-4 * np.log(2) * ((lam - c) / fwhm) ** 2)
        srf = srf * (lam ** 2)        # equal weight per nm, not per wavenumber
        m = srf > 1e-4 * srf.max()
        s, w = sigma[m], srf[m]
        dr = np.empty((len(dw), len(amf)))
        for j, a in enumerate(amf):
            base = (w * np.exp(-s * W0 * PPMM * a)).sum()
            for i, x in enumerate(dw):
                dr[i, j] = (w * np.exp(-s * (W0 + x) * PPMM * a)).sum() / base - 1
        out["dr" + b[1:]] = dr
        k = np.searchsorted(dw, 1000)
        print(f"{b}: dR/R at 1000 ppm*m, amf 2.5 = {np.interp(2.5, amf, dr[k]):.4f}")
    np.savez(C.WORK / "ch4_lut.npz", **out)


if __name__ == "__main__":
    main()
