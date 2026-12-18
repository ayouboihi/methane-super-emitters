# Can Sentinel-2 see Europe's methane super-emitters?

**How large must a methane plume be for Sentinel-2 to see it, and what does that mean for coal mines and landfills in Europe and around the Mediterranean?**
4,743 Carbon Mapper plumes (imaging spectrometers: Tanager, EMIT, AVIRIS-3, GAO) matched with Sentinel-2 scenes taken within 3 h, a U-Net trained on synthetic plumes built from HITRAN absorption, and a detection limit per surface type, applied to all 236 sources Carbon Mapper has seen in the study region.

**[Interactive map](https://ayouboihi.github.io/methane-super-emitters/)** · paper draft in [`paper/`](paper/)

![Detection limit by scene noise](outputs/fig3_detection_limit.png)

## Main results

- **The detection limit depends on the surface, not only on the plume.** Scene noise σ (how much the B12/B11 signal changes between scenes without any methane) sorts scenes into three classes. Plumes detected half of the time at a 5 % false-alarm rate:
  quietest third (mostly deserts) **5 t/h** (90 % interval 4.5–6.0); middle third 17 t/h (14–21); noisiest third **not reached** up to 80 t/h. These limits come from synthetic plumes on real scenes.
- **Real plumes appear harder to detect, but the sample is small.** Of the 28 evaluated real plumes ≥ 5 t/h, 8 were flagged (3 of 6 in quiet, 4 of 12 in medium, 1 of 10 in noisy scenes). That is too few for a precise real-plume limit.
- **Most coincident plumes are invisible.** The median plume is 0.47 t/h; below 5 t/h detection was at chance level for both the U-Net and the classic multi-band multi-pass method. For plumes ≥ 5 t/h the U-Net reached AUC 0.73 (multi-band multi-pass 0.58) on regions it never saw.
- **Europe and the Mediterranean:** the 236 sources sit on noisy surfaces (73 % in the noisiest class; coal mines in Poland and Ukraine noisiest) and emit a median of 1 t/h. At **only 1 of 236 sources** (an oil & gas site in Syria) does the largest observed plume exceed the synthetic limit of its surface class. U-Net flags at European sources (8.9 % of 2,437 clear scenes) are barely above the false-alarm rate, so they are not a record of emission events. With this method, Sentinel-2 cannot verify typical emissions of European sources; more sensitive instruments are needed.

![European sources against the detection limit](outputs/fig5_europe.png)

## Data (all open, no account needed)

| Data | Use |
|---|---|
| Carbon Mapper CH4 plume catalogue (41,000 plumes, 2016–2026; CC BY 4.0) | truth plumes, shapes, emission rates, wind, sources |
| Sentinel-2 L2A, 20 m (Microsoft Planetary Computer) | detection |
| HITRAN2020 CH4 lines via HAPI | absorption in B11/B12 (look-up table) |
| Natural Earth countries | maps |

## Method

1. **Plumes and pairs** (`01`): plumes clustered into sources (DBSCAN, 500 m); Sentinel-2 scenes within ±3 h, < 40 % cloud.
2. **Radiative transfer** (`02`): fractional B11/B12 change per ppm·m and air mass from HITRAN lines and the Sentinel-2 response (5,000 ppm·m: B12 −1.6 %, B11 −0.3 %).
3. **Chips** (`03`, `04`): 128 × 128 px at 20 m around each plume; reference = per-pixel median of up to 3 clear earlier scenes; baseline-04.00 offset removed; plume-free chips near other sources; split by 2° cells (70/15/15), study region held out completely.
4. **U-Net** (`05`): 13 input features (multi-band multi-pass, single-pass, band ratios, reflectances), trained on real Carbon Mapper plume shapes inserted into plume-free scenes (0.2–40 t/h); mask + column enhancement.
5. **Evaluation** (`06`, `07`): chip score within 500 m of the source; thresholds for 5 % false alarms on plume-free validation scenes; detection limit by logistic fit of POD against log emission, per scene-noise tercile, for synthetic and real plumes.
6. **Europe** (`08`): 12 clear scenes 2017–2026 at every source in the study region → scene noise, applicable detection limit, U-Net detections.
7. **Figures and map** (`09`, `10`).

## Run

```bash
./run.sh scripts/01_plumes.py
./run.sh scripts/02_absorption.py
./run.sh scripts/03_chips.py pairs && ./run.sh scripts/03_chips.py background && ./run.sh scripts/03_chips.py europe
./run.sh scripts/04_dataset.py
ENV=torchenv ./run.sh scripts/05_train.py 25          # ~1.8 h on 8 CPU cores
ENV=torchenv ./run.sh scripts/06_evaluate.py
ENV=torchenv ./run.sh scripts/07_detectability.py
ENV=torchenv ./run.sh scripts/08_europe.py
ENV=torchenv ./run.sh scripts/09_figures.py && ./run.sh scripts/10_webmap.py
./run.sh -m pytest tests
```

About 2.5 GB of chips are downloaded; nothing has to be fetched by hand.

## Limitations

- The limits describe this U-Net with these reference scenes, not a physical bound of Sentinel-2; other methods may do better.
- Training used synthetic plumes only; fine-tuning on real plumes or longer reference time series might lower the limit somewhat (an 8-scene robust reference gave only a small gain).
- The truth comes from a different instrument 0–3 h apart; intermittent sources make some "missed" plumes simply absent at the Sentinel-2 time.
- Emission rates from the U-Net column estimate did not match Carbon Mapper (log r −0.38), so only detections are reported.
- Carbon Mapper covers regions targeted by campaigns; the 236 European sources are not a complete inventory.

## Licence

Code MIT. Data remain under their own licences (Carbon Mapper CC BY 4.0; Copernicus Sentinel data).
