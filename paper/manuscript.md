---
title: "How large must a methane plume be for Sentinel-2 to see it? A detection-limit study with 4,700 coincident Carbon Mapper plumes, and what it means for Europe"
author: "Ayoub Oihi (Independent researcher, Schwetzingen, Germany; ayouboihi9@gmail.com)"
---

# Abstract

Sentinel-2 is the only free satellite that has imaged every methane source on Earth every few days since 2017, and several studies have used its shortwave-infrared bands to detect large plumes from oil and gas facilities, coal mines and landfills. Published detection limits of 1–5 t CH4 h⁻¹ come mostly from desert scenes and from synthetic tests. We test detection on real plumes and derive limits from synthetic plumes inserted into real scenes. Carbon Mapper plumes observed by imaging spectrometers (Tanager, EMIT, AVIRIS-3, GAO) were matched with Sentinel-2 scenes taken within three hours (4,743 plumes, median time difference 1.1 h), and the chips were split by region so that no site is used for both training and testing; all plumes in Europe and around the Mediterranean were held out. A U-Net trained on real plume shapes inserted into plume-free scenes with a HITRAN-based radiative-transfer look-up table, and the classic multi-band multi-pass method, were evaluated with a fixed 5 % false-alarm rate. Detection depends above all on how much the surface itself changes between scenes. We measure this as scene noise, the robust spread of the multi-band multi-pass signal. In the quietest third of scenes, mostly arid, synthetic plumes were detected half of the time at 5.2 t/h (90 % interval 4.5–6.0); in the middle third at 17 t/h (14–21); in the noisiest third, plumes were not detected reliably at any emission rate tested (up to 80 t/h). Real plumes appeared harder to detect, but only 28 of those evaluated were ≥ 5 t/h (8 flagged), too few for a precise limit. On the test regions the U-Net reached an area under the curve of 0.73 for plumes ≥ 5 t/h (multi-band multi-pass 0.58). European and Mediterranean sources sit on noisy surfaces (73 % of the 236 sources fall in the noisiest third, only 8 % in the quietest) and emit a median of 1 t/h, so the largest observed plume exceeds the synthetic detection limit of our method at only one of them, an oil and gas site in Syria. Detection rates at European sources (7–10 % of 2,437 clear scenes) barely exceeded the false-alarm rate. With the method tested here, Sentinel-2 is suited to rare very large events over quiet surfaces, not to verifying typical European sources.

**Keywords:** methane; Sentinel-2; point sources; detection limit; deep learning; landfills; coal mines; EU Methane Regulation

# 1. Introduction

A small number of very large point sources, often called super-emitters, account for a large share of anthropogenic methane emissions from oil and gas production, coal mining and waste (Duren et al., 2019; Lauvaux et al., 2022; Maasakkers et al., 2022). Because methane has a short atmospheric lifetime, stopping these emissions is one of the fastest ways to slow near-term warming. The EU Methane Regulation (Regulation (EU) 2024/1787) now requires operators of oil, gas and coal facilities to measure and report their emissions, and from 2027 it extends requirements to imported fossil energy. Satellite observations are an obvious way to check such reports independently.

Sentinel-2 was designed for land surfaces, but its bands 11 (≈1.6 µm) and 12 (≈2.2 µm) overlap methane absorption, more strongly in band 12. Comparing the two bands and an earlier scene (the multi-band multi-pass method) reveals large plumes (Varon et al., 2021). This has been used to monitor oil and gas plumes in Turkmenistan and Algeria (Irakulis-Loitxate et al., 2022; Ehret et al., 2022) and, more recently, to train deep-learning detectors (Vaughan et al., 2024; Rouet-Leduc and Hulbert, 2024). Gorroño et al. (2023) showed with simulations that the detection limit ranges from about 1 t/h over homogeneous bright deserts to well above 10 t/h over vegetated or heterogeneous surfaces.

What has been missing is a large-scale test on real plumes with independent truth. Since 2024, imaging spectrometers on satellites and aircraft have produced tens of thousands of quantified plumes, published openly by Carbon Mapper. Many of them were observed within hours of a Sentinel-2 overpass. This makes it possible to ask directly: which of these plumes does Sentinel-2 see, and how does this depend on the emission rate and the surface? We answer this for 4,743 coincident plumes and apply the result to the 236 sources that Carbon Mapper has observed in Europe and around the Mediterranean, where the large sources are coal mines in Poland and Ukraine and landfills in Spain, Türkiye, Greece and North Africa.

# 2. Data and methods

## 2.1 Plumes and sources

The Carbon Mapper methane plume catalogue (41,000 plumes, 2016–2026) provides for every plume its origin, emission rate with uncertainty, 10 m wind, sector and a concentration raster in ppm·m. Plumes were grouped into sources by DBSCAN clustering with a 500 m radius (10,375 sources). The study region is 34–72° N, 11° W–40° E (236 sources, 1,196 plumes).

## 2.2 Coincident Sentinel-2 scenes

For every plume we searched Sentinel-2 L2A scenes (Microsoft Planetary Computer) taken within 3 h of the airborne or satellite observation, with less than 40 % cloud cover. 4,766 plumes had such a scene (median |Δt| 1.1 h); 4,743 chips could be cut. Each chip is 128 × 128 pixels at 20 m (2.56 km) centred on the plume origin, with bands B02, B03, B04, B8A, B11 and B12. The reference for each chip is the per-pixel median of up to three clear scenes (< 10 % cloud) of the same tile taken 10–120 days earlier. The radiometric offset of processing baseline 04.00 (from January 2022) was removed. The Carbon Mapper concentration raster was resampled to the chip grid as truth.

Plume-free chips (5,650) were cut at random dates near sources outside the study region, shifted by 3–15 km so that the source itself is not in the chip.

## 2.3 Radiative transfer

The fractional change in B11 and B12 reflectance caused by a methane column enhancement ΔΩ was computed from HITRAN2020 lines (Gordon et al., 2022) with HAPI (Kochanov et al., 2016), assuming Voigt line shapes at 1 atm and 288 K, a Gaussian spectral response of Sentinel-2A, and an air-mass factor of 1/cos θ_sun + 1. For an air-mass factor of 2.5, an enhancement of 5,000 ppm·m reduces B12 by 1.6 % and B11 by 0.3 %.

## 2.4 Detectors

The **multi-band multi-pass (MBMP)** signal is the difference between the B12/B11 ratio anomaly of the target scene and that of the reference (Varon et al., 2021). The **U-Net** (Ronneberger et al., 2015; 1.1 million parameters) takes 13 inputs: MBMP, the single-pass signals of target and reference, log band ratios, and the visible, near-infrared and shortwave bands. It predicts a plume mask and ΔΩ per pixel. It was trained only on synthetic plumes. Real plume shapes from the training regions (2,534 Carbon Mapper rasters) were rotated, flipped and shifted, scaled to emission rates log-uniform between 0.2 and 40 t/h, and inserted into plume-free training chips through the look-up table. The loss was a weighted binary cross-entropy for the mask plus a smooth-L1 term for log ΔΩ. Training ran for 25 epochs; the epoch with the best area under the curve on real validation plumes ≥ 2 t/h was kept.

Both detectors give a chip score: the largest (3 × 3 smoothed) value within 500 m of the plume origin. Comparing at chip level, rather than pixel by pixel, is necessary because the plume moves several kilometres in the 1–2 h between the two observations.

## 2.5 Spatial split and detection limit

Chips were assigned to training (70 %), validation (15 %) and test (15 %) by a hash of their 2° grid cell; all chips in the study region form a separate set that was never used for training or model selection. Thresholds were set on plume-free validation chips for a 5 % false-alarm rate. The probability of detection (POD) as a function of emission rate *q* was fitted with a logistic function of log *q*; *q*₅₀ and *q*₉₀ are the rates detected 50 % and 90 % of the time.

## 2.6 Scene noise

The scene noise σ of a chip is the robust standard deviation (1.4826 × median absolute deviation) of the MBMP signal outside a 600 m disc around the centre. It measures how much the surface changes between target and reference (soil moisture, vegetation, construction, water, clouds and shadows). Chips were placed in three strata at the terciles of the plume-free validation chips (σ < 1.9 %, 1.9–3.8 %, > 3.8 %), each with its own 5 % false-alarm threshold (realised false-alarm rate on test chips: 5.8 %). The theoretical limit per stratum comes from 1,600 synthetic plumes with test-region shapes on test chips (0.3–80 t/h); the observed detection rate comes from real plumes in the test regions and the study region. Intervals for *q*₅₀ are 90 % bootstrap intervals (500 resamples).

## 2.7 European and Mediterranean sources

For each of the 236 sources in the study region, up to 12 clear scenes spread over 2017–2026 were processed in the same way. The median σ of a source places it in a stratum and so gives its expected detection limit. A source counts as above the limit if its largest Carbon Mapper plume exceeds the synthetic *q*₅₀ of its stratum. This is optimistic, because real plumes appear harder to detect than synthetic ones.

# 3. Results

## 3.1 Most coincident plumes are invisible to Sentinel-2

With a single 5 % false-alarm threshold, the POD of real test plumes did not rise above the false-alarm rate below 5 t/h for either detector (Table 1). Most plumes in the catalogue are small (median 0.47 t/h; only 88 of 4,743 are ≥ 5 t/h). For plumes ≥ 5 t/h the U-Net reached an area under the curve of 0.73 against plume-free test chips, the MBMP 0.58. Across the evaluation sets, the largest flagged plumes were oil and gas releases in Russia (49 t/h), Turkmenistan (22 t/h) and at an offshore platform in Mexico (21 t/h, validation set; below the stricter threshold for noisy scenes used in Section 3.2). Examples are shown in Fig. 2.

**Table 1.** Probability of detection of real test plumes at a 5 % false-alarm rate (single threshold).

| Emission (t/h) | n | U-Net | MBMP |
|---|---|---|---|
| < 0.5 | 145 | 0.16 | 0.07 |
| 0.5–1 | 75 | 0.03 | 0.03 |
| 1–2 | 58 | 0.02 | 0.09 |
| 2–5 | 59 | 0.05 | 0.07 |
| ≥ 5 | 22 | 0.14 | 0.05 |

## 3.2 Detection limit depends on the surface

Splitting the scenes by noise changes the picture (Fig. 3). In the quietest third of scenes (σ < 1.9 %; mostly deserts in Central Asia, the Middle East and North Africa, Fig. 4b), synthetic plumes were detected half of the time at 5.2 t/h (90 % interval 4.5–6.0) and 90 % of the time at 20 t/h, at the upper end of published limits for arid regions (1–5 t/h). In the middle third, *q*₅₀ rose to 17 t/h (14–21). In the noisiest third, POD stayed below 0.2 even at 60 t/h. For real plumes ≥ 5 t/h the order was the same: 3 of 6 were flagged in quiet scenes, 4 of 12 in medium scenes and 1 of 10 in noisy scenes. These numbers are too small to give a limit: the logistic fit puts *q*₅₀ at 21 t/h in quiet scenes, but its 90 % bootstrap interval runs from 7 t/h to no upper bound, and in medium scenes from 8 t/h to no upper bound.

The point estimates suggest that real plumes are harder to detect than synthetic ones, but the sample does not allow the size of the difference to be stated. A difference would be plausible: emissions are intermittent, so a source that emitted during the Carbon Mapper observation may have emitted less an hour later, and the emission rate refers to the Carbon Mapper time, not to the Sentinel-2 overpass. We did not test these explanations separately.

## 3.3 Emission rates

The integrated mass enhancement of detected plumes, combined with the Carbon Mapper wind, did not reproduce Carbon Mapper emission rates (test plumes: correlation of log rates −0.38, n = 32). Near the detection limit, the U-Net's column estimate is dominated by surface noise. We therefore report detections only, not emission rates.

## 3.4 European and Mediterranean sources

The 236 sources were processed on 2,437 clear scenes between 2017 and 2026 (Fig. 5). Their scenes were much noisier than the global plume-free scenes (median σ 5.3 % against 2.8 %, Fig. 4a): 173 sources (73 %) fall in the noisiest stratum, 45 in the middle and only 18 in the quietest. Coal mines had the noisiest scenes (median σ 8.5 %; Upper Silesia and the Donbas, with vegetation, water bodies and seasonal change), followed by oil and gas sites (7.0 %) and landfills (4.4 %). Landfills in Spain and Türkiye were the least noisy, but still at the boundary between the middle and noisy strata.

At the same time the sources are small: the median Carbon Mapper plume is 0.97 t/h, and only 14 sources have ever produced a plume ≥ 5 t/h. Comparing each source's largest plume with the synthetic detection limit of its stratum, one source (0.4 %, an oil and gas site in Syria with σ = 0.7 %, a median plume of 5.8 t/h and a largest of 7.3 t/h) is above the limit; it accounts for 1.8 % of the summed median emissions. In the noisiest stratum no limit was reached, so sources there count as below it whatever their size. That includes the largest source in the region (49 t/h, Russia), where the one coincident plume was in fact flagged.

The U-Net flagged 218 of the 2,437 scenes (8.9 %), against 122 expected false alarms. The excess was largest in the noisiest stratum (9.6 % of scenes, against 7.7 % and 7.4 % in the quieter strata), where real detections are least likely. This suggests a somewhat higher false-alarm rate on European scenes than on the global test scenes, and that most flags are false alarms. They cannot be used as a record of emission events without independent confirmation.

# 4. Discussion

The main result is that the Sentinel-2 detection limit is not a single number. For the method tested here it ranges from about 5 t/h over the quietest, mostly arid scenes to above the tested range over the noisiest third. Scene noise as defined here captures much of this, and it can be computed for any site from a handful of scenes without any plume. This makes it a practical screening tool: before using Sentinel-2 at a facility, compute σ and look up the detection limit.

The test was strict in two ways. Thresholds were fixed by a false-alarm rate on independent plume-free scenes, and the truth came from independent instruments, not from plumes found in the same Sentinel-2 data. Detection rates reported from visual inspection of selected scenes over known hotspots are therefore not comparable. The U-Net separated large plumes better than the MBMP method (22 test plumes). Any method faces the same difficulty: an enhancement of 5,000 ppm·m lowers B12 by only about 1.6 %, while the surface signal between two scenes varies by about 9 % at Polish sources. Spatial context and better references can recover part of this, so the limits given here are those of our method, not a physical bound of the sensor.

Several limitations apply. Training used synthetic plumes only. A model fine-tuned on real plumes, or using longer time series of reference scenes (we tested an eight-scene robust reference with only a small gain), might do somewhat better. The noise strata were defined from plume-free scenes outside the study region; scenes in winter at high latitudes, with low sun and snow, are not well represented. The Carbon Mapper catalogue is biased towards regions that were targeted by airborne campaigns and towards sources that were emitting at the time of observation.

For the EU Methane Regulation, our results suggest that Sentinel-2 can help with rare very large events at quiet sites, but that this method cannot verify the typical emissions of European sources, which are around 1 t/h and mostly sit on noisy surfaces. More sensitive observations are better suited: imaging spectrometers such as Tanager, EMIT and the upcoming CHIME mission, or ground and aircraft measurements.

# 5. Conclusions

1. Of 4,743 Carbon Mapper plumes with a Sentinel-2 scene within three hours, most are too small for Sentinel-2; with a 5 % false-alarm rate, detection of plumes below 5 t/h was at chance level.
2. The detection limit depends on scene noise: for synthetic plumes about 5 t/h in the quietest third of scenes, 17 t/h in the middle third, and not reached up to 80 t/h in the noisiest third.
3. Real plumes appear harder to detect than synthetic ones, but with 28 evaluated plumes ≥ 5 t/h (8 flagged) the difference cannot be quantified. More coincident large plumes are needed.
4. European and Mediterranean sources are small (median 1 t/h) and sit on noisy surfaces (73 % in the noisiest third): at only one of 236 sources does the largest observed plume exceed the detection limit of our method. Verifying typical emissions there needs more sensitive instruments.

# CRediT authorship contribution statement

**Ayoub Oihi:** Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Visualization, Writing – original draft, Writing – review and editing.

# Declaration of competing interest

The author declares no competing interests.

# Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

# Data availability

All input data are open (Carbon Mapper, CC BY 4.0; Copernicus Sentinel-2 via Microsoft Planetary Computer; HITRAN). Code and derived data: https://github.com/ayouboihi/methane-super-emitters; interactive map: https://ayouboihi.github.io/methane-super-emitters/.

# Declaration of generative AI and AI-assisted technologies in the writing process

During the preparation of this work the author used Claude (Anthropic) to write analysis code and to draft and edit the text. After using this tool, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.

# References

Carbon Mapper, 2026. Carbon Mapper methane plume catalogue [dataset]. https://data.carbonmapper.org (accessed 17 December 2026).

Duren, R.M., Thorpe, A.K., Foster, K.T., Rafiq, T., Hopkins, F.M., Yadav, V., et al., 2019. California's methane super-emitters. Nature 575, 180–184. https://doi.org/10.1038/s41586-019-1720-3

Ehret, T., De Truchis, A., Mazzolini, M., Morel, J.-M., d'Aspremont, A., Lauvaux, T., Duren, R., Cusworth, D., Facciolo, G., 2022. Global tracking and quantification of oil and gas methane emissions from recurrent Sentinel-2 imagery. Environ. Sci. Technol. 56, 10517–10529. https://doi.org/10.1021/acs.est.1c08575

European Parliament and Council, 2024. Regulation (EU) 2024/1787 of 13 June 2024 on the reduction of methane emissions in the energy sector and amending Regulation (EU) 2019/942. Off. J. Eur. Union L 2024/1787.

Gordon, I.E., Rothman, L.S., Hargreaves, R.J., Hashemi, R., Karlovets, E.V., Skinner, F.M., et al., 2022. The HITRAN2020 molecular spectroscopic database. J. Quant. Spectrosc. Radiat. Transf. 277, 107949. https://doi.org/10.1016/j.jqsrt.2021.107949

Gorroño, J., Varon, D.J., Irakulis-Loitxate, I., Guanter, L., 2023. Understanding the potential of Sentinel-2 for monitoring methane point emissions. Atmos. Meas. Tech. 16, 89–107. https://doi.org/10.5194/amt-16-89-2023

Irakulis-Loitxate, I., Guanter, L., Maasakkers, J.D., Zavala-Araiza, D., Aben, I., 2022. Satellites detect abatable super-emissions in one of the world's largest methane hotspot regions. Environ. Sci. Technol. 56, 2143–2152. https://doi.org/10.1021/acs.est.1c04873

Kochanov, R.V., Gordon, I.E., Rothman, L.S., Wcisło, P., Hill, C., Wilzewski, J.S., 2016. HITRAN Application Programming Interface (HAPI): A comprehensive approach to working with spectroscopic data. J. Quant. Spectrosc. Radiat. Transf. 177, 15–30. https://doi.org/10.1016/j.jqsrt.2016.03.005

Lauvaux, T., Giron, C., Mazzolini, M., d'Aspremont, A., Duren, R., Cusworth, D., Shindell, D., Ciais, P., 2022. Global assessment of oil and gas methane ultra-emitters. Science 375, 557–561. https://doi.org/10.1126/science.abj4351

Maasakkers, J.D., Varon, D.J., Elfarsdóttir, A., McKeever, J., Jervis, D., Mahapatra, G., et al., 2022. Using satellites to uncover large methane emissions from landfills. Sci. Adv. 8, eabn9683. https://doi.org/10.1126/sciadv.abn9683

Ronneberger, O., Fischer, P., Brox, T., 2015. U-Net: Convolutional networks for biomedical image segmentation. In: Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015, LNCS 9351, pp. 234–241. https://doi.org/10.1007/978-3-319-24574-4_28

Rouet-Leduc, B., Hulbert, C., 2024. Automatic detection of methane emissions in multispectral satellite imagery using a vision transformer. Nat. Commun. 15, 3801. https://doi.org/10.1038/s41467-024-47754-y

Varon, D.J., Jervis, D., McKeever, J., Spence, I., Gains, D., Jacob, D.J., 2021. High-frequency monitoring of anomalous methane point sources with multispectral Sentinel-2 satellite observations. Atmos. Meas. Tech. 14, 2771–2785. https://doi.org/10.5194/amt-14-2771-2021

Vaughan, A., Mateo-García, G., Gómez-Chova, L., Růžička, V., Guanter, L., Irakulis-Loitxate, I., 2024. CH4Net: a deep learning model for monitoring methane super-emitters with Sentinel-2 imagery. Atmos. Meas. Tech. 17, 2583–2593. https://doi.org/10.5194/amt-17-2583-2024
