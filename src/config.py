"""Shared paths and constants for the methane super-emitter project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
WORK = ROOT / "data" / "work"
OUT = ROOT / "outputs"
DOCS = ROOT / "docs"

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2 = "sentinel-2-l2a"
PLUMES = RAW / "carbonmapper" / "plumes_ch4.csv"
EUROPE = (-11.0, 34.0, 40.0, 72.0)        # lon_min, lat_min, lon_max, lat_max: Europe and the Mediterranean
CHIP_M = 5120                              # chip size in metres (256 px at 20 m)
PIX = 20                                   # metres
BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]
MAX_DT_H = 3.0                             # max time between Carbon Mapper and Sentinel-2 for validation pairs
for p in (WORK, OUT, DOCS):
    p.mkdir(parents=True, exist_ok=True)
