"""
synthetic.py
============
Writes a synthetic dataset with the same file layout as the Kibi Area inputs, so that the whole
workflow can be run without the restricted data:

    <out_dir>/Rasters/        AS_Kibi.tif, RTE_Inv_Kibi.tif, LD_Kibi_big.tif, K_Kibi.tif, Th_Kibi.tif,
                              U_Kibi.tif, K_Th_Kibi.tif, U_Th_Kibi.tif
    <out_dir>/Shapefiles/     Au_known.shp (occurrences), Au_Kibi_Proper.shp (soil samples with Au_Ave__pp
                              in ppb), merged_au_non_au_occ.shp (published labels, Target 1/0),
                              Geology_Kibi.shp (GEO_SYMBOL polygons)

IMPORTANT. The synthetic data are randomly generated. They are not derived from, and are not
statistically representative of, the Ghana Geological Survey Authority airborne data or the Kibi
Gold Fields soil geochemistry. They reproduce the pipeline, not the published results.

This module does not need a .env file:

    python synthetic.py                 # writes ./synthetic_demo
    cp .env.synthetic .env              # then run kibi_mpm.py
"""
from __future__ import annotations
import os
import numpy as np
import rasterio
from rasterio.transform import from_origin, xy as cell_centre
import geopandas as gpd
from shapely.geometry import Point, Polygon
from scipy import ndimage

FILES = {"AS": "AS_Kibi.tif", "RTE_Inv": "RTE_Inv_Kibi.tif", "LD": "LD_Kibi_big.tif", "K": "K_Kibi.tif",
         "eTh": "Th_Kibi.tif", "eU": "U_Kibi.tif", "K_eTh": "K_Th_Kibi.tif", "eU_eTh": "U_Th_Kibi.tif"}
CRS = "EPSG:32630"


def _smooth(rs, shape, sigma):
    return ndimage.gaussian_filter(rs.standard_normal(shape), sigma)


def make_synthetic(out_dir="synthetic_demo", height=140, width=150, cell=100.0, n_occ=110,
                   n_samples=1300, n_published_neg=112, seed=0):
    """Writes the synthetic rasters and point/polygon files and returns out_dir."""
    rs = np.random.RandomState(seed)
    os.makedirs(f"{out_dir}/Rasters", exist_ok=True)
    os.makedirs(f"{out_dir}/Shapefiles", exist_ok=True)
    x0, y_top = 765000.0, 706000.0
    T = from_origin(x0, y_top, cell, cell)
    H, W = height, width
    yy, xx = np.mgrid[0:H, 0:W]

    # latent "deposit-like" field: two mineralised zones along a NE trend
    latent = (np.exp(-(((yy - 0.35 * H) ** 2) / (2 * (0.10 * H) ** 2) + ((xx - 0.30 * W) ** 2) / (2 * (0.12 * W) ** 2)))
              + 0.8 * np.exp(-(((yy - 0.70 * H) ** 2) / (2 * (0.09 * H) ** 2) + ((xx - 0.65 * W) ** 2) / (2 * (0.10 * W) ** 2))))
    latent /= latent.max()

    # evidential layers (scales loosely follow the real grids, values are arbitrary)
    spec = {"AS": (0.015, 0.012, 1.0), "RTE_Inv": (-31684.0, 12.0, 0.8), "LD": (130.0, 38.0, -1.0),
            "K": (49.0, 10.0, 0.3), "eTh": (24.0, 6.6, -0.2), "eU": (20.6, 3.8, 0.1),
            "K_eTh": (2.2, 1.0, 0.2), "eU_eTh": (0.9, 0.2, 0.0)}
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=CRS, transform=T, nodata=-9999.0)
    for name, (mu, sd, w) in spec.items():
        band = mu + sd * (w * (latent - latent.mean()) / latent.std() * 0.6 + _smooth(rs, (H, W), 3) * 6.0)
        if name == "AS":
            band = np.abs(band)
        band = band.astype("float32")
        band[:4, :6] = -9999.0                                   # a few no-data cells, as in real grids
        with rasterio.open(f"{out_dir}/Rasters/{FILES[name]}", "w", **prof) as dst:
            dst.write(band, 1)

    def to_xy(flat):
        r, c = np.unravel_index(flat, (H, W))
        x, y = cell_centre(T, r, c)
        return np.asarray(x) + rs.uniform(-cell / 3, cell / 3, len(flat)), np.asarray(y) + rs.uniform(-cell / 3, cell / 3, len(flat))

    valid = np.ones((H, W), bool); valid[:4, :6] = False
    # known occurrences
    p = (latent ** 3) * valid; p = p.ravel() / p.sum()
    ox, oy = to_xy(rs.choice(H * W, n_occ, p=p, replace=False))
    gpd.GeoDataFrame({"Au_Occ": np.ones(n_occ, int)}, geometry=[Point(a, b) for a, b in zip(ox, oy)],
                     crs=CRS).to_file(f"{out_dir}/Shapefiles/Au_known.shp")

    # soil samples on survey lines over part of the area, gold grade tied to the latent field
    lines = np.zeros((H, W), bool); lines[::6, int(0.1 * W):int(0.9 * W)] = True; lines &= valid
    q = (lines * (0.2 + latent)).ravel(); q /= q.sum()
    pick = rs.choice(H * W, n_samples, p=q, replace=False)
    sx, sy = to_xy(pick)
    au = np.exp(np.log(20) + 2.0 * latent.ravel()[pick] + 0.8 * rs.standard_normal(n_samples))
    gpd.GeoDataFrame({"Au_Ave__pp": au.round(1)}, geometry=[Point(a, b) for a, b in zip(sx, sy)],
                     crs=CRS).to_file(f"{out_dir}/Shapefiles/Au_Kibi_Proper.shp")

    # published labels: occurrences (Target 1) and random points beyond 400 m (Target 0)
    from scipy.spatial import cKDTree
    cand_x, cand_y = to_xy(rs.choice(np.flatnonzero(valid.ravel()), 4000, replace=False))
    far = cKDTree(np.c_[ox, oy]).query(np.c_[cand_x, cand_y])[0] > 400
    nx, ny = cand_x[far][:n_published_neg], cand_y[far][:n_published_neg]
    lab = gpd.GeoDataFrame({"Target": np.r_[np.ones(n_occ, int), np.zeros(len(nx), int)]},
                           geometry=[Point(a, b) for a, b in zip(np.r_[ox, nx], np.r_[oy, ny])], crs=CRS)
    lab.to_file(f"{out_dir}/Shapefiles/merged_au_non_au_occ.shp")

    # geology: oblique belts, with the mineralised zones on bvm and tcq
    x1, y1 = x0 + W * cell, y_top - H * cell
    cuts = np.linspace(-0.25, 1.25, 7)
    codes = ["gskf", "bsa", "bvm", "tcq", "bvm", "bvf"]
    polys = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        def X(f, y):  # belt boundary as a line oblique to north
            return x0 + f * (x1 - x0) + 0.35 * (y - y1)
        polys.append(Polygon([(X(a, y1), y1), (X(b, y1), y1), (X(b, y_top), y_top), (X(a, y_top), y_top)]))
    bbox = Polygon([(x0, y1), (x1, y1), (x1, y_top), (x0, y_top)])
    geo = gpd.GeoDataFrame({"GEO_SYMBOL": codes}, geometry=[pg.intersection(bbox) for pg in polys], crs=CRS)
    geo = geo[geo.geometry.area > 0].reset_index(drop=True)
    geo.to_file(f"{out_dir}/Shapefiles/Geology_Kibi.shp")
    print(f"Synthetic dataset written to {os.path.abspath(out_dir)} "
          f"({n_occ} occurrences, {n_samples} soil samples, {len(nx)} published random negatives).")
    print("These data are randomly generated and do NOT reproduce the published results.")
    return out_dir


if __name__ == "__main__":
    make_synthetic()
