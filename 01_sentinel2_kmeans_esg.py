"""Module 1 - Sentinel-2 multi-temporal land-cover and mine-footprint monitoring, Shurugwi, Zimbabwe.

Real Copernicus Sentinel-2 L2A surface reflectance (Microsoft Planetary Computer STAC) for a
dry-season baseline (2018) and a recent epoch (2025). Spectral indices (NDVI, NDWI, BSI) and
reflectance bands are clustered with K-Means fitted on BOTH epochs together, so one set of class
definitions is applied to both years. Open water is mapped separately with the NDWI > 0 rule
because it is too rare in the dry season to form its own cluster. One 10 m pixel = 0.01 ha.
"""
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import bounds as window_bounds, from_bounds
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
DATA, FIGS, OUT = ROOT / "data", ROOT / "figures", ROOT / "outputs"
BBOX = [29.995, -19.735, 30.060, -19.670]  # WGS84 lon/lat: western flank of the Great Dyke, SE of Shurugwi town
EPOCHS = {"baseline": 2018, "recent": 2025}
BANDS = ["B02", "B03", "B04", "B08", "B11"]  # blue, green, red, NIR (10 m); SWIR1 (20 m -> 10 m)
# K-Means classes, ordered from highest to lowest centroid NDVI; water is a separate NDWI rule.
CLASSES = ["Dense / Woodland Vegetation", "Grassland / Savanna Scrub",
           "Sparse Cover, Bare Soil & Weathered Ultramafic Rock", "Fresh Mine Disturbance: Open Pits, Dumps & Tailings"]
SHORT = ["Dense /\nwoodland", "Grassland /\nsavanna scrub", "Sparse cover /\nbare soil", "Fresh pits,\ndumps & tailings",
         "Open water\n(NDWI > 0)"]
WATER = "Open Water / Settling Ponds (NDWI > 0)"
COLOURS = ["#009E73", "#F0E442", "#BBBBBB", "#D55E00", "#0072B2"]  # Okabe-Ito + neutral grey (colourblind-safe)
PIXEL_HA = 0.01
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})


def fetch_epoch(name, year):
    """Return (reflectance[5, rows, cols], metadata) for the clearest late-dry-season scene, cached in data/."""
    cache = DATA / f"s2_{name}_{year}.tif"
    if not cache.exists():
        catalog = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                            modifier=planetary_computer.sign_inplace)
        items = catalog.search(collections=["sentinel-2-l2a"], bbox=BBOX, datetime=f"{year}-05-01/{year}-09-30",
                               query={"eo:cloud_cover": {"lt": 10}}).item_collection()
        # Prefer near-cloud-free scenes closest to 20 August, so both epochs share the same phenology.
        clear = [i for i in items if i.properties["eo:cloud_cover"] < 1.0] or list(items)
        item = min(clear, key=lambda i: abs((i.datetime.replace(tzinfo=None) - datetime(year, 8, 20)).days))
        with rasterio.open(item.assets["B04"].href) as ref:
            win = from_bounds(*transform_bounds("EPSG:4326", ref.crs, *BBOX), ref.transform)
            win = win.round_offsets().round_lengths()
            profile = dict(driver="GTiff", height=int(win.height), width=int(win.width), count=len(BANDS),
                           dtype="uint16", crs=ref.crs, transform=ref.window_transform(win), compress="deflate")
            utm_bounds = window_bounds(win, ref.transform)
        layers = []
        for band in BANDS:  # windowed read: only the ~7 km crop is downloaded, never the full 110 km tile
            with rasterio.open(item.assets[band].href) as src:
                layers.append(src.read(1, window=from_bounds(*utm_bounds, src.transform),
                                       out_shape=(profile["height"], profile["width"]), resampling=Resampling.bilinear))
        # Processing baseline >= 04.00 (from Jan 2022) adds a +1000 DN offset; remove it so 2018 and 2025 are comparable.
        offset = 1000 if float(item.properties["s2:processing_baseline"]) >= 4.0 else 0
        dn = np.clip(np.stack(layers).astype("int32") - offset, 0, 10000).astype("uint16")
        with rasterio.open(cache, "w", **profile) as dst:
            dst.write(dn)
            dst.update_tags(scene_id=item.id, date=str(item.datetime.date()),
                            cloud_cover=round(item.properties["eo:cloud_cover"], 4), offset_removed=offset)
    with rasterio.open(cache) as src:
        meta = src.tags() | {"bounds": list(src.bounds)}
        return src.read().astype("float32") / 10000.0, meta


def features(refl):
    """Spectral indices + raw bands -> (n_pixels, 6) feature table, plus NDVI and NDWI maps."""
    b02, b03, b04, b08, b11 = refl
    ndvi = (b08 - b04) / (b08 + b04 + 1e-6)
    ndwi = (b03 - b08) / (b03 + b08 + 1e-6)
    bsi = ((b11 + b04) - (b08 + b02)) / ((b11 + b04) + (b08 + b02) + 1e-6)
    return np.stack([ndvi, ndwi, bsi, b04, b08, b11]).reshape(6, -1).T, ndvi, ndwi


def true_colour(refl):
    rgb = np.dstack([refl[2], refl[1], refl[0]])
    return np.clip(rgb / 0.22, 0, 1) ** 0.85  # same fixed stretch for both years so colours are comparable


def scale_bar(ax, extent):
    x0, y0 = extent[0] + 0.35, extent[2] + 0.35
    ax.plot([x0, x0 + 1], [y0, y0], color="black", lw=3, solid_capstyle="butt")
    ax.text(x0 + 0.5, y0 + 0.12, "1 km", ha="center", va="bottom", fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))


def style_map(ax, title):
    ax.set_title(title, loc="left")
    ax.set(xlabel="Easting (km, UTM 35S)", ylabel="Northing (km, UTM 35S)")
    ax.ticklabel_format(useOffset=False)


def main():
    for folder in (DATA, FIGS, OUT):
        folder.mkdir(exist_ok=True)
    refl, meta, ndvi, water, tables = {}, {}, {}, {}, {}
    for name, year in EPOCHS.items():
        refl[name], meta[name] = fetch_epoch(name, year)
        tables[name], ndvi[name], ndwi = features(refl[name])
        water[name] = ndwi > 0  # McFeeters (1996) open-water rule
        print(f"{name}: {meta[name]['scene_id']}  date={meta[name]['date']}  cloud={meta[name]['cloud_cover']}%")
    shape = ndvi["baseline"].shape

    # K-Means on both epochs stacked together -> identical class definitions for 2018 and 2025.
    stacked = np.vstack(list(tables.values()))
    scaler = StandardScaler().fit(stacked)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10).fit(scaler.transform(stacked))
    centroids = scaler.inverse_transform(kmeans.cluster_centers_)  # back to physical units
    lookup = np.empty(4, dtype=int)
    lookup[np.argsort(-centroids[:, 0])] = np.arange(4)  # cluster id -> class index, ranked by centroid NDVI
    classmap = {n: lookup[kmeans.predict(scaler.transform(tables[n]))].reshape(shape) for n in EPOCHS}

    area = {n: {c: round(float((classmap[n] == k).sum() * PIXEL_HA), 1) for k, c in enumerate(CLASSES)}
            | {WATER: round(float(water[n].sum() * PIXEL_HA), 2)} for n in EPOCHS}
    mine = CLASSES[3]
    mine_change = area["recent"][mine] - area["baseline"][mine]
    newly_disturbed = (classmap["recent"] == 3) & (classmap["baseline"] != 3)
    d_ndvi = ndvi["recent"] - ndvi["baseline"]
    results = {
        "bbox_wgs84": BBOX, "window_area_ha": round(shape[0] * shape[1] * PIXEL_HA, 1),
        "scenes": {n: {k: meta[n][k] for k in ("scene_id", "date", "cloud_cover")} for n in EPOCHS},
        "kmeans_centroids": {CLASSES[lookup[c]]: dict(zip(["NDVI", "NDWI", "BSI", "B04", "B08", "B11"],
                                                          np.round(centroids[c].astype(float), 3).tolist())) for c in range(4)},
        "class_area_ha": area,
        "mine_disturbance_ha": {"baseline": area["baseline"][mine], "recent": area["recent"][mine],
                                "net_change_ha": round(mine_change, 1),
                                "net_change_pct": round(100 * mine_change / area["baseline"][mine], 1),
                                "newly_disturbed_ha": round(float(newly_disturbed.sum() * PIXEL_HA), 1)},
        "ndvi": {"mean_baseline": round(float(ndvi["baseline"].mean()), 4),
                 "mean_recent": round(float(ndvi["recent"].mean()), 4),
                 "mean_delta_whole_window": round(float(d_ndvi.mean()), 4),
                 "mean_delta_newly_disturbed": round(float(d_ndvi[newly_disturbed].mean()), 4)},
    }

    # ---------- Figure 1: true colour + K-Means maps ----------
    left, bottom, right, top = meta["baseline"]["bounds"]
    extent = [left / 1000, right / 1000, bottom / 1000, top / 1000]  # UTM km
    dates = {n: meta[n]["date"] for n in EPOCHS}
    fig, axes = plt.subplots(2, 2, figsize=(10, 10.4), constrained_layout=True)
    for col, n in enumerate(EPOCHS):
        axes[0, col].imshow(true_colour(refl[n]), extent=extent)
        style_map(axes[0, col], f"({'ab'[col]}) {n.title()} true colour (B4-B3-B2), {dates[n]}")
        classes = np.where(water[n], 4, classmap[n])  # water drawn on top of the K-Means classes
        axes[1, col].imshow(classes, cmap=ListedColormap(COLOURS), vmin=-0.5, vmax=4.5,
                            extent=extent, interpolation="nearest")
        style_map(axes[1, col], f"({'cd'[col]}) {n.title()} K-Means land cover, {dates[n]}")
    for ax in axes.flat:
        scale_bar(ax, extent)
    labels = [f"{c} (K-Means)" for c in CLASSES] + [WATER]
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(COLOURS, labels)], loc="lower center",
               ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.075), fontsize=9)
    fig.suptitle("Sentinel-2 L2A, Shurugwi chromite district (western flank of the Great Dyke), Zimbabwe", fontsize=11)
    fig.savefig(FIGS / "fig1_sentinel2_kmeans_footprint.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------- Figure 2: delta-NDVI map + class-area bars ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw={"width_ratios": [1, 1.05]},
                                   constrained_layout=True)
    im = ax1.imshow(d_ndvi, cmap="BrBG", norm=TwoSlopeNorm(0, -0.4, 0.4), extent=extent)
    hotspots = ndimage.binary_opening(newly_disturbed, iterations=2)  # drop isolated pixels, keep coherent workings
    ax1.contour(np.flipud(hotspots), levels=[0.5], colors="black", linewidths=0.7, extent=extent)
    fig.colorbar(im, ax=ax1, shrink=0.85, label=r"$\Delta$NDVI (2025 $-$ 2018)", extend="both")
    ax1.plot([], [], color="black", lw=0.8, label="New mine disturbance since 2018")
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.9)
    scale_bar(ax1, extent)
    style_map(ax1, r"(a) $\Delta$NDVI and new mine-disturbance outlines")
    x, w = np.arange(5), 0.38
    for i, (n, hatch) in enumerate([("baseline", ""), ("recent", "//")]):
        bars = ax2.bar(x + (i - 0.5) * w, list(area[n].values()), w, color=COLOURS, edgecolor="black", lw=0.6,
                       hatch=hatch)
        ax2.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
    ax2.set_xticks(x, SHORT)
    ax2.set_ylabel("Area (ha)")
    ax2.set_ylim(0, max(max(a.values()) for a in area.values()) * 1.15)
    ax2.legend(handles=[Patch(facecolor="white", edgecolor="black", label=f"Baseline ({dates['baseline']})"),
                        Patch(facecolor="white", edgecolor="black", hatch="//", label=f"Recent ({dates['recent']})")],
               loc="upper right", frameon=False)
    ax2.set_title(f"(b) Class areas; fresh mine disturbance {area['baseline'][mine]:.0f} → {area['recent'][mine]:.0f} ha "
                  f"({mine_change:+.0f} ha)", loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGS / "fig2_ndvi_change_2018_2025.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary_path = OUT / "results_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["module1_sentinel2_kmeans"] = results
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
