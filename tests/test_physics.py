"""Checks of the absorption look-up table and the L2A offset rule."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_lut_monotonic_and_b12_stronger():
    z = np.load(ROOT / "data" / "work" / "ch4_lut.npz")
    for k in ("dr11", "dr12"):
        assert z[k][0].max() == 0                       # no plume, no change
        assert (np.diff(z[k], axis=0) <= 0).all()       # more methane, darker
    assert (z["dr12"][1:] < z["dr11"][1:]).all()        # B12 absorbs more than B11


def test_lut_magnitude():
    # about -6 to -7 % in B12 for 1 mol m-2 (24,500 ppm*m) at an air mass of 2.5 (Varon et al., 2021: a few %)
    z = np.load(ROOT / "data" / "work" / "ch4_lut.npz")
    i = np.searchsorted(z["dw_ppmm"], 24500)
    j = np.searchsorted(z["amf"], 2.5)
    assert -0.09 < z["dr12"][i, j] < -0.03


def test_offset_rule():
    m = load("03_chips")
    assert m.offset("S2A_MSIL2A_20190601T100031_R122_T32UMA_20190601T112305") == 0
    assert m.offset("S2A_MSIL2A_20220815T071631_R006_T40SBJ_20240713T210110") == 1000   # reprocessed
    assert m.offset("S2C_MSIL2A_20250518T070641_R106_T40SBH_20250518T105823") == 1000
