# Methane super-emitters in Europe and the Mediterranean from Sentinel-2

## Question

Which coal mines and landfills in Europe and around the Mediterranean emit methane plumes large enough to be seen by Sentinel-2, how often have they done so since 2017, and what is the smallest plume Sentinel-2 can reliably detect over these surfaces?

Since August 2024 the EU Methane Regulation (2024/1787) requires coal mines and the oil and gas sector to measure and report methane, and from 2027 it applies to imports too. Sentinel-2 is the only free satellite that has looked at every site every few days since 2017, so it can show whether large emissions are persistent or occasional. Germany itself has almost no large point sources (one plume in the Carbon Mapper catalogue); the large ones are next door: the Upper Silesian coal basin in Poland, and landfills in Spain, Türkiye, Greece and Morocco.

## Data (all open, no accounts)

| Data | Use | Source |
|---|---|---|
| Carbon Mapper plume catalogue (41,000 CH4 plumes, 2016–2026, Tanager, EMIT, AVIRIS-3, GAO) | labels, plume shapes, emission rates, source locations | api.carbonmapper.org (CC BY 4.0) |
| Sentinel-2 L2A, bands B2–B12 at 20 m | detection | Microsoft Planetary Computer |
| HITRAN CH4 line list | CH4 absorption in B11 and B12 | hitran.org via HAPI |

## Method

1. **Sources.** Cluster Carbon Mapper plumes into sources (DBSCAN, 500 m). Study region: 34–72° N, 11° W–40° E (≈ 1,200 plumes; Poland 241, Spain 236, Türkiye 152, Ukraine 104, Morocco 31).
2. **Radiative transfer.** Fractional absorption in B11 and B12 as a function of the CH4 column enhancement and air mass, from HITRAN lines and the Sentinel-2 spectral response (look-up table).
3. **Training data.** Real plume shapes (Carbon Mapper concentration rasters) inserted into Sentinel-2 scenes of many surfaces worldwide, scaled to emission rates of 0.2–40 t/h with the look-up table: the model sees realistic plumes on real backgrounds with known truth. Background scenes from training sites only.
4. **Model.** U-Net (PyTorch) on the target scene and a reference made from earlier clear scenes (B11, B12, B8A, B4 and the classic multi-band multi-pass ratio), predicting a plume mask and the column enhancement per pixel. Baseline: the classic multi-band multi-pass method with a threshold.
5. **Validation on real plumes.** Carbon Mapper plumes with a Sentinel-2 image within 3 h (≈ 2,000 cases worldwide), split by region so no site is used for both training and testing. Result: probability of detection as a function of emission rate, wind and surface type, i.e. the detection limit.
   Done: 4,766 coincident plumes (median |Δt| 1.1 h), 143 in the study region. Because the plume moves in the 1–2 h between the two overpasses, the comparison is made at chip level (largest probability within 500 m of the source), not pixel by pixel.
5b. **Scene noise.** The robust spread of the multi-band multi-pass signal outside the source area measures how much the surface itself changes between scenes. Detection limits are given per noise tercile, each with its own 5 % false-alarm threshold; synthetic plumes on test scenes give the theoretical limit, real plumes the observed one.
6. **Emission rates.** Integrated mass enhancement with the Carbon Mapper wind, compared with the coincident Carbon Mapper rates (tried; not reliable at these signal levels, see Findings).
7. **European sources.** Twelve clear scenes 2017–2026 at every European and Mediterranean source: local scene noise, the detection limit that follows from it, and the detections the model makes there. (A full time series and the E-PRTR comparison were dropped once the detection limit turned out to be far above typical European emissions.)
8. **Map.** Interactive Leaflet map with every source, its detections and its time series.

## Outputs

- Detection-limit curve for Sentinel-2 over coal and landfill surfaces (the central result).
- Source list with detection frequency and emission rates 2017–2026.
- Web map (GitHub Pages), figures, paper.

## Risks

- Most European landfill plumes are 0.3–1.5 t/h, near or below what Sentinel-2 can see; the detection limit is itself the result, and the time series will cover the sources above it.
- Surface changes (water, wet soil, construction) look like plumes in the ratio; the reference scenes and the U-Net are meant to suppress them, and every European detection is checked against the plume direction and wind.
- L2A instead of L1C: the atmospheric correction does not use B11/B12 for the CH4 band ratio, and the synthetic training uses the same product, so the bias is shared.

## Findings (December 2026)

- Pixel-wise comparison with the Carbon Mapper truth fails: the plume moves several kilometres between the two overpasses. Evaluation is therefore at chip level.
- With one 5 % false-alarm threshold, detection of real test plumes < 5 t/h is at chance level; U-Net AUC for ≥ 5 t/h 0.73 (MBMP 0.58).
- The detection limit is set by scene noise σ. 50 % detection: low-noise third 5.2 t/h (synthetic) / ≈ 21 t/h (real); middle third 17 t/h (synthetic); noisy third not reached.
- Real plumes are ≈ 4× harder to detect than synthetic ones of the same shape (intermittency, movement, rate refers to airborne time).
- European/Mediterranean sources: median σ 0.53 % (global 0.28 %), 73 % in the noisy third, median emission 0.97 t/h; only 1 of 236 sources is monitorable even optimistically. U-Net flags at European sources (8.9 % of scenes) are barely above the false-alarm rate.
- Emission rates from the integrated mass enhancement did not match Carbon Mapper; only detections are reported.
