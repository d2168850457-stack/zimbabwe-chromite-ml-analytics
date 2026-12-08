# Zimbabwe Chromite: Satellite Footprint Monitoring and ML-Assisted Tribute Valuation

A small, transparent Python portfolio linking three things I have worked on as a geology undergraduate: remote sensing of mining impacts, chromite gravity beneficiation, and the economics of per-tonne tribute agreements on Zimbabwe's chromite fields.

| Module | Data | Methods |
|---|---|---|
| **1. Sentinel-2 mine-footprint monitoring** | **Real** Copernicus Sentinel-2 L2A imagery (Microsoft Planetary Computer) | NDVI / NDWI / BSI, K-Means clustering, change detection |
| **2. Plant yield model + tribute valuation** | **Simulated** benchmark of 300 plant shifts (no company records) | Linear Regression vs Random Forest, 5-fold CV, 5,000-run Monte Carlo |

The code is two procedural scripts (~360 lines of code in total), with no frameworks and nothing hidden.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python 01_sentinel2_kmeans_esg.py         # ~20 s first run (downloads ~7 km crops only), instant afterwards
python 02_ml_beneficiation_montecarlo.py  # ~4 s
```

All numbers below are copied from `outputs/results_summary.json`, which both scripts write.

---

## Module 1 – Sentinel-2 land cover and mine-footprint change, Shurugwi (2018 → 2025)

**Study area.** A 7.0 × 7.3 km window (695 × 732 pixels, 5,087 ha; WGS84 bbox `29.995, -19.735, 30.060, -19.670`) south-east of Shurugwi town, on the western flank of the Great Dyke. Shurugwi (formerly Selukwe) is one of Zimbabwe's principal chromite districts. A wider preview of the imagery showed a NNE-trending belt of new open-cast workings in this window, so I moved the initial box slightly east to cover it.

**Data.** Two near-cloud-free Sentinel-2 L2A scenes from the same MGRS tile (35KRU). Each is the scene closest to 20 August, so both epochs are at the same late-dry-season stage:

| Epoch | Scene | Date | Scene cloud |
|---|---|---|---|
| Baseline | `S2B_MSIL2A_20180820T074609_R135_T35KRU_…` | 2018-08-20 | 0.03 % |
| Recent | `S2A_MSIL2A_20250820T075021_R135_T35KRU_…` | 2025-08-20 | 0.0001 % |

Bands B02, B03, B04 and B08 (10 m) and B11 (20 m, bilinearly resampled to 10 m) are read as a *windowed* crop from the cloud-optimised GeoTIFFs, so the full 110 km tile is never downloaded. The crops are cached in `data/`. ESA processing baseline 04.00 (from January 2022) adds a +1000 DN offset to L2A reflectance. The script removes it from the 2025 scene, because otherwise every index difference between the epochs would be biased.

**Method.**
1. Indices: NDVI = (B8 − B4)/(B8 + B4); NDWI = (B3 − B8)/(B3 + B8) (McFeeters, 1996); BSI = ((B11 + B4) − (B8 + B2))/((B11 + B4) + (B8 + B2)) (Rikimaru et al., 2002).
2. Six standardised features per pixel, `[NDVI, NDWI, BSI, B4, B8, B11]`, from **both years pooled** (~1.0 M pixels). `KMeans(n_clusters=4, random_state=42)` is fitted once, so 2018 and 2025 are classified with identical class definitions.
3. Clusters are named deterministically by ranking their centroid NDVI (table below).
4. Area = pixel count × 0.01 ha.

| K-Means class (ranked by centroid NDVI) | NDVI | NDWI | BSI | B4 | B11 |
|---|---|---|---|---|---|
| Dense / woodland vegetation | 0.58 | −0.59 | 0.03 | 0.06 | 0.22 |
| Grassland / savanna scrub | 0.43 | −0.52 | 0.17 | 0.08 | 0.25 |
| Sparse cover, bare soil & weathered ultramafic rock | 0.25 | −0.41 | 0.25 | 0.11 | 0.29 |
| **Fresh mine disturbance: open pits, dumps & tailings** | **0.14** | −0.36 | **0.26** | **0.21** | **0.42** |

**A note on water.** My original plan had a fourth "water / settling pond" cluster. On the real data, K-Means did not produce one: in August the window has only 0.9 ha (2018) and 2.7 ha (2025) of pixels with NDWI > 0, far too few to form a cluster. The cluster with the "highest NDWI" was actually the bright, freshly excavated pit and dump material, with NDWI −0.36, which is not water. I therefore name the four clusters from what their centroids show, and map open water separately with the standard NDWI > 0 rule.

### Results

| | 2018 | 2025 | Change |
|---|---|---|---|
| Fresh mine disturbance (pits, dumps, tailings) | 36.1 ha | 287.3 ha | **+251.2 ha (≈ 8×)** |
| Pixels newly classed as mine disturbance | – | 267.7 ha | |
| Mean ΔNDVI on newly disturbed pixels | | | **−0.30** |
| Mean ΔNDVI over whole window | | | −0.011 |
| Open water (NDWI > 0) | 0.9 ha | 2.7 ha | +1.9 ha |

![Figure 1](figures/fig1_sentinel2_kmeans_footprint.png)
**Figure 1.** True-colour composites (a, b) and K-Means land-cover maps (c, d). A NNE-trending belt of open-cast workings and waste dumps, about 5 km long, appeared between 2018 and 2025. It follows the western edge of the Great Dyke ridge.

![Figure 2](figures/fig2_ndvi_change_2018_2025.png)
**Figure 2.** (a) ΔNDVI (2025 − 2018); black outlines are coherent patches newly classed as mine disturbance (morphological opening removes isolated pixels). (b) Class areas in both epochs.

**Interpretation.** Vegetation loss is concentrated where new workings appear (mean ΔNDVI −0.30), while the window as a whole barely changes (−0.011). The footprint signal is therefore local and not caused by a regional dry year. The rise in "dense vegetation" and fall in "grassland" mostly reflect differences in rainfall and phenology between the two years. They should not be read as land-cover change.

**Limitations.**
- There is no field or high-resolution validation, so the class maps have no accuracy assessment (confusion matrix). This is the obvious next step.
- Spectra alone cannot tell a chromite pit from any other fresh excavation, road cut or quarry. The 36 ha baseline figure includes roads and an older quarry.
- Two single-date images cannot separate gradual change from seasonal noise. A dense time series would be stronger.
- Settling ponds that are shallow, turbid or dry fall below the NDWI > 0 threshold.

---

## Module 2 – Gravity-plant yield model and per-tonne tribute valuation

**Context.** In two summer internships at a Zimbabwean chromite gravity plant (ball mill → spiral concentrators → shaking tables → washing), I saw that the key commercial question is simple: *what minimum pit grade justifies paying a claim holder $X per tonne of run-of-mine (ROM) ore?*

**Data: a simulated benchmark, stated plainly.** No company data are used. `data/chromite_plant_batches.csv` contains 300 simulated shift batches. The response equation is written out in `recovery_model()`, and its *shape* follows standard gravity-circuit behaviour:

| Input | Range | Effect on Cr₂O₃ recovery |
|---|---|---|
| ROM head grade | 22–44 % Cr₂O₃ | Saturating: R = 87 − 214·exp(−grade/12) → ~58 % at 24 %, ~80 % at 42 % |
| Slimes < 75 µm | 8–28 % | −0.55 points per % above 16 % (fines lost to the settling pond) |
| Feed rate | 12–28 t/h | −0.04·(tph − 20)² above 20 t/h (spirals/tables overloaded) |
| Target concentrate grade | 47–51 % Cr₂O₃ | −1.5 points per % above 49 % (grade–recovery trade-off) |

Random sampling noise of σ = 2.0 % is added. Concentrate **mass yield then follows from mass balance**: yield = head grade × recovery / concentrate grade.

**Models.** 80/20 train/test split; 5-fold cross-validation on the training set.

| Target | Model | CV R² (mean ± sd) | Test R² | Test RMSE |
|---|---|---|---|---|
| Mass yield (%) | Linear Regression | 0.987 ± 0.002 | **0.990** | **1.41** |
| Mass yield (%) | Random Forest (150 trees, depth 8) | 0.973 ± 0.002 | 0.980 | 2.02 |
| Recovery (%) | Linear Regression | 0.904 ± 0.018 | 0.909 | 2.64 |
| Recovery (%) | Random Forest | 0.910 ± 0.009 | **0.926** | **2.38** |

Random Forest feature importances for yield: head grade 0.961, target grade 0.018, slimes 0.016, feed rate 0.004.

**An honest finding.** Random Forest is *not* automatically better.
- **Mass yield:** with 240 training rows, the simple linear model wins. Mass balance makes yield almost linear in head grade, and Random Forest can only approximate a smooth curve as a staircase (Fig. 3b).
- **Recovery:** Random Forest edges ahead, because recovery contains genuinely non-linear effects (saturation, the overload threshold).

![Figure 3](figures/fig3_ml_grade_recovery_model.png)
**Figure 3.** (a, b) Recovery and mass yield against head grade, coloured by slime fraction, with Random Forest predictions at 11 % and 25 % slimes. (c) Feature importance (impurity-based). (d) Predicted vs actual yield on the 60 held-out batches.

**Monte Carlo tribute valuation.** The trained Random Forest predicts concentrate yield inside 5,000 simulated outcomes for a 10,000 t ROM parcel:

| Variable | Assumption |
|---|---|
| Head grade | Normal(31.5, 3.2) % Cr₂O₃, clipped to the 22–44 % training range |
| Slimes | Normal(16, 3.5) % |
| Model error | Normal(0, 2.02) % added to predicted yield (the test RMSE) |
| Mining, haulage and processing cost | Normal($34, $4) per t ROM |
| Concentrate value (48–50 % Cr₂O₃, plant-gate net of inland logistics) | Normal($195, $22) per t concentrate |
| Tribute fee | $28 per t ROM (swept $15–45 in the decision map) |

Net margin per tonne of ROM = yield × concentrate value − cost − tribute fee.

| Result at $28/t tribute | Value |
|---|---|
| Mean margin | **$25.4 / t ROM** |
| Mean parcel profit (undiscounted) | **$253,800** (median $243,500) |
| 5th-percentile parcel outcome | −$46,800 |
| **Probability of loss** | **8.2 %** |
| **Break-even ROM grade (Random Forest)** | **26.6 % Cr₂O₃** |
| Break-even grade, linear model / noise-free equation | 25.5 % / 25.4 % |

Break-even grade by tribute fee (Random Forest): $15 → 23.1 %, $20 → 24.1 %, $25 → 24.9 %, $30 → 26.8 %, $35 → 27.2 %, $40 → 27.4 %, $45 → 30.9 % Cr₂O₃.

![Figure 4](figures/fig4_monte_carlo_tribute_valuation.png)
**Figure 4.** (a) Distribution of parcel profit over 5,000 trials. Loss outcomes are shown in vermillion. (b) Expected net margin across head grade and tribute fee. The bold line is the $0/t break-even cut-off from the Random Forest; the dashed line is the same cut-off from the noise-free equation.

**Answering the field question.** At $28/t, a pit needs roughly **≥ 26–27 % Cr₂O₃** to break even on average. The prospect modelled (mean 31.5 %) still carries an ~8 % chance of losing money on a 10,000 t parcel. The Random Forest break-even is about 1.2 percentage points *more conservative* than the noise-free equation. Tree models flatten predictions near the edges of their training data and approximate smooth curves as steps; the jagged bold line in Fig. 4b shows this.

**Limitations.**
- All plant data are simulated, so the model reproduces my assumptions rather than discovering new metallurgy. Its value is the workflow, which can be re-run once real shift logs are available.
- Prices and costs are illustrative and treated as independent. In reality ore grade, slimes and price can be correlated.
- Profit is undiscounted single-parcel cash, not a project NPV.
- Impurity-based importance favours continuous, high-variance features. Permutation importance would be a useful check.

---

## Repository

```text
01_sentinel2_kmeans_esg.py          Module 1 (real Sentinel-2 data)
02_ml_beneficiation_montecarlo.py   Module 2 (simulated benchmark + Monte Carlo)
data/                               Cached Sentinel-2 crops (GeoTIFF) and the simulated batch CSV
figures/                            Four 300-dpi figures
outputs/results_summary.json        All reported numbers
```

## How this was built

I chose the questions, the study area, the data sources and the methods, drawing on my two summer placements at a chromite gravity plant in Zimbabwe. I wrote the code with AI coding assistants, then ran both scripts, checked the outputs against the imagery and the equations, and wrote up the results and limitations above. Keeping the code short and procedural was deliberate, so that every step can be read and explained.

## References

- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
- McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. *International Journal of Remote Sensing*, 17(7), 1425–1432.
- Rikimaru, A., Roy, P. S. & Miyatake, S. (2002). Tropical forest cover density mapping. *Tropical Ecology*, 43(1), 39–47.
- Rouse, J. W. et al. (1974). Monitoring vegetation systems in the Great Plains with ERTS. *NASA SP-351*, 309–317.
- Contains modified Copernicus Sentinel data (2018, 2025), accessed via Microsoft Planetary Computer.
