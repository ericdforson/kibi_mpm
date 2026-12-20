"""
aux_func.py
===========
Core code of the Kibi Area study

    "Sampled versus assumed negatives in gold prospectivity mapping from airborne magnetic and
     radiometric data in the Kibi Area, Ghana"

This module is a clarity refactor of the working Jupyter notebook that produced every table and
figure of the manuscript. The logic, settings and random seeds are the notebook's own. Every
function and class of the notebook is defined at module level, and every notebook cell that does
work is one stage function (for example `stage_3_1_spatial_cross_validation`). The stages run in
the notebook order and share their results as module-level names, exactly as the notebook cells
shared them, so the random-number stream, and therefore every published number, is unchanged.

The top-level workflow (run everything, check the published numbers, write summary statistics,
make a synthetic dataset) is in `kibi_mpm.py`.

Settings
--------
The study settings are listed below with the values used for the manuscript. Any of them can be
changed in the `.env` file of the working directory (see `.env.example`), without editing this file.
A `.env` file must exist before this module is imported.

Data
----
The airborne geophysical grids belong to the Ghana Geological Survey Authority and the soil
geochemical data to Kibi Gold Fields. They are not distributed with this code. `kibi_mpm.make_synthetic()`
writes a synthetic dataset with the same file layout, which exercises the workflow but does not
reproduce the published results.
"""
from __future__ import annotations
import os
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

if not os.path.exists(".env"):
    raise FileNotFoundError("Missing .env file in the current directory. Copy .env.example to .env "
                            "and edit the paths before importing this module.")

# ==================================================================================================
# SETTINGS (values used for the manuscript; override any of them in .env)
# ==================================================================================================
# ---------------- Area-specific settings ----------------
AREA_NAME  = "Kibi Area"
AREA_SLUG  = "kibi"
RASTER_DIR = "./data/Rasters/"
# The 8 airborne layers of the published DT and KNN study, {name: file}. Each name is tied explicitly to its
# file. AS is listed first because the first file defines the reference grid (LD_Kibi_big.tif is on another
# grid and is resampled onto it).
PREDICTORS = {
    "AS":      "AS_Kibi.tif",
    "RTE_Inv": "RTE_Inv_Kibi.tif",
    "LD":      "LD_Kibi_big.tif",
    "K":       "K_Kibi.tif",
    "eTh":     "Th_Kibi.tif",
    "eU":      "U_Kibi.tif",
    "K_eTh":   "K_Th_Kibi.tif",
    "eU_eTh":  "U_Th_Kibi.tif",
}
RESAMPLE_FACTOR = 1             # the Kibi grids are small (214 x 225 cells), so no resampling is needed

# ---- Point sets ----
POSITIVE_FILE  = "./data/Shapefiles/Au_known.shp"     # KNOWN GOLD OCCURRENCES (every point is used)
POSITIVE_QUERY = None                 # optional filter on POSITIVE_FILE, e.g. "Target == 1". None = use all points
GEOCHEM_FILE   = "./data/Shapefiles/Au_Kibi_Proper.shp"   # all geochemical samples (Au_Ave__pp in ppb), source of the lows
LOW_QUERY      = "Au_Ave__pp < 50"    # SAMPLED low-gold sites. Any low sharing a cell with a known occurrence is dropped
STERILE_FILE   = "./data/Shapefiles/merged_au_non_au_occ.shp"   # labels of the published run
STERILE_QUERY  = "Target == 0"        # the 112 random non-Au points placed beyond 400 m in the published run
NEG_LABEL      = "Published random negatives"   # wording used in tables and figures
LABEL_X, LABEL_Y, LABEL_CRS = None, None, None
BOUNDARY_FILE  = None           # set to the licence polygon if one exists
BLOCK_SIZE_M   = 1000           # spatial CV block size. stage 1.3 must report at least 5 occupied blocks,
                                # otherwise reduce to 750
NEG_BUFFER_M   = 400            # the buffer used to place the published random negatives
OUT_DIR        = "./outputs/"
LINEAMENT_FILE = None           # optional mapped lineaments / faults (lines)
LD_NAME        = "LD"           # lineament density layer
TARGET_MIN_AREA_KM2 = 0.05      # cells are roughly 80 m, so a target needs several cells
NEAR_KNOWN_KM  = 0.5            # targets within this distance of an occurrence are "near-known"
LEAD_MODELS    = ["OC-SVM", "Bagging-PU", "MaxEnt", "Isolation Forest", "DT benchmark", "KNN benchmark"]
BASELINE       = "DT benchmark"   # benchmark drawn as the reference curve in the figures
HOST_UNITS     = None           # units compared in Stage 4.7. None = the two units with most occurrences

# ---- Benchmarks: the published DT and KNN models (best GridSearchCV settings of the published study) ----
DT_PARAMS      = dict(criterion="entropy", max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None)
KNN_PARAMS     = dict(n_neighbors=3, weights="distance", metric="manhattan")

# ---- Stage 7. Negative-selection experiment (Module A) and map stability (Module B) ----
NEG_BUFFERS    = [400, 1000, 2000]  # buffer radii (m) around training occurrences
N_NEG_REPEATS  = 20                 # random negative draws per strategy
STRATEGY_LEARNERS = ["DT", "KNN", "RF"]
WRITE_STRATEGY_MAPS = True          # full-area GeoTIFF per strategy (first repeat, first learner)

# ---------------- Modelling settings (shared defaults, change only if needed) ----------------
N_FOLDS        = 5          # outer spatial folds (reduced automatically if too few occupied blocks)
N_INNER        = 3          # inner spatial folds for tuning OC-SVM and MaxEnt
N_BG_TRAIN     = 20000      # unlabelled / background cells used to fit PU, MaxEnt and unsupervised models
N_BG_EVAL      = 20000      # disjoint random area sample used to rank held-out occurrences
                            # (both are capped at half the valid cells, so the small Kibi grid is handled)
OCSVM_NU       = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
OCSVM_GAMMA    = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]   # gamma = value / number of features
OCSVM_PCA_VAR  = None       # e.g. 0.95 to run OC-SVM on principal components
GMM_MAX_COMPONENTS = 3
PU_BAGS        = 200        # bags for Bagging-PU
EN_UNLABELED   = 5000       # unlabelled cells for the Elkan-Noto classifier
MAXENT_BG      = 10000      # background points for MaxEnt
MAXENT_BETA    = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
MAXENT_FEATURES = ["linear", "quadratic", "hinge"]
N_BOOT         = 2000       # block-bootstrap replicates
CLASS_BREAKS   = [0.60, 0.80, 0.90, 0.95]  # area percentiles separating VL, L, M, H, VH (60/20/10/5/5 % of area)
AGREE_TOP      = 0.90       # agreement map counts methods placing a cell in the top 10 % of the area
PI_BG          = 5000       # area cells used in permutation importance
PI_REPEATS     = 10
CHUNK          = 250000     # cells per prediction chunk (lower it if memory is short)
CMAP           = "Spectral_r"   # map colour scale. Use "Greys" for fully monochrome maps
FIG_DPI        = 600          # resolution of every saved figure
RANDOM_STATE   = 42
# ---------------- Target extraction and characterisation ----------------
TARGET_MAP     = "Consensus"   # map used for classes, characterisation and targets (any model name or "Consensus")
TARGET_MIN_PCT = 0.90          # targets = connected cells in the top 10 % of the area
HIGH_LD_PCT    = 0.75          # "high lineament density" = LD in the top 25 % of the area
LINEAMENT_BUFFER_M = 250       # reports the share of each target within this distance of a mapped lineament
BLOCK_SENS_FACTORS = [0.5, 2.0]   # block sizes (x BLOCK_SIZE_M) for the sensitivity test
GEO_CMAP       = "tab20"       # colours for geological units on the target map (use "Greys" for monochrome)

# ---------------- Geology ----------------
# Ghana 1:1,000,000 geological map (GEOMAP) clipped to the Kibi Area, UTM zone 30N. With GEOLOGY_FILE = None the
# geology stages (4.7 by unit, 6.3, 6.4 and Fig. S5) are skipped and the target map is drawn over the consensus map.
GEOLOGY_FILE   = "./data/Shapefiles/Geology_Kibi.shp"
GEOLOGY_FIELD  = "GEO_SYMBOL"     # unit codes (bvm, tcq, bsa, ...). Other options: "Legend_Tex", "Stratigrap"
# Display names for the GEO_SYMBOL codes, condensed from the map legend (Legend_Tex)
GEOLOGY_LABELS = {
    "bvm":  "Basaltic flow/subvolcanic rock (bvm)",
    "bvf":  "Dacitic to rhyolitic flow/subvolcanic rock (bvf)",
    "bsa":  "Argillitic/pelitic sediment (bsa)",
    "bs":   "Sediment/volcaniclastic sediment, locally mica schist (bs)",
    "tcq":  "Tarkwaian sandstone and conglomerate (tcq)",
    "gskf": "K-feldspar-rich granitoid, granite and monzonite (gskf)",
    "gsb":  "Biotite granitoid (gsb)",
    "msd":  "Mafic dyke, dolerite (msd)",
}


# ==================================================================================================
# IMPORTS USED BY THE STAGES
# ==================================================================================================
import os, glob, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.features import rasterize
import geopandas as gpd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon, rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.svm import OneClassSVM
from sklearn.mixture import GaussianMixture
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu
from scipy import ndimage
from rasterio.features import shapes as rio_shapes
from shapely.geometry import shape as shp_shape
from sklearn.metrics import roc_curve, average_precision_score
import re
from itertools import combinations
from string import ascii_lowercase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.warp import transform as warp_xy
from matplotlib.patches import Polygon
from matplotlib.colors import ListedColormap
from PIL import Image
import platform, sklearn, scipy, rasterio as _rio, geopandas as _gpd, matplotlib as _mpl


# ==================================================================================================
# .env OVERRIDES AND DISPLAY HELPER
# ==================================================================================================
import dotenv

_LIST_TYPES = {"OCSVM_NU": float, "OCSVM_GAMMA": float, "MAXENT_BETA": float, "CLASS_BREAKS": float,
               "BLOCK_SENS_FACTORS": float, "NEG_BUFFERS": float, "HOST_UNITS": str}
_NONE_TYPES = {"OCSVM_PCA_VAR": float, "HOST_UNITS": list, "LABEL_CRS": str}
_FIXED = {"DT_PARAMS", "KNN_PARAMS", "GEOLOGY_LABELS"}      # published model settings and map legend


def _parse(key, raw, current):
    """Converts a .env string to the type of the setting it replaces."""
    raw = raw.strip()
    if raw.lower() in ("none", ""):
        return None
    if key == "PREDICTORS":                                   # "AS:AS_Kibi.tif,RTE_Inv:RTE_Inv_Kibi.tif,..."
        return {k.strip(): v.strip() for k, v in (p.split(":", 1) for p in raw.split(",") if p.strip())}
    kind = type(current) if current is not None else _NONE_TYPES.get(key, str)
    if kind is bool:
        return raw.lower() in ("1", "true", "yes")
    if kind is int:
        return int(float(raw))
    if kind is float:
        return float(raw)
    if kind is list:
        items = [x.strip() for x in raw.split(",") if x.strip()]
        conv = _LIST_TYPES.get(key) or (type(current[0]) if current else str)
        if key == "NEG_BUFFERS":
            return [int(float(x)) if float(x).is_integer() else float(x) for x in items]
        return [conv(x) for x in items]
    return raw


def get_config(env_path=".env") -> dict:
    """Reads the .env file and returns {setting: value} for every setting it changes."""
    changed = {}
    for key, raw in dotenv.dotenv_values(env_path).items():
        if key not in globals() or key.startswith("_") or not key.isupper():
            print(f"WARNING: .env key {key} is not a setting of this module and is ignored.")
            continue
        if key in _FIXED:
            print(f"WARNING: {key} is fixed to the published value and cannot be changed in .env.")
            continue
        changed[key] = _parse(key, raw, globals()[key])
    return changed


CONFIG = get_config()
globals().update(CONFIG)


def display(*objs):
    """Prints tables in full width (stands in for the notebook display)."""
    with pd.option_context("display.width", 200, "display.max_columns", 40, "display.max_rows", 200):
        for o in objs:
            print(o.to_string() if isinstance(o, (pd.DataFrame, pd.Series)) else o)


# ==================================================================================================
# DEFINITIONS (functions and classes, in the order of the stages that introduce them)
# ==================================================================================================

# ---- Stage 1.1  Load the evidential layers

def _clean(a, nodata):
    a = a.astype("float32")
    if nodata is not None and np.isfinite(nodata):
        a[a == nodata] = np.nan
    a[~np.isfinite(a)] = np.nan
    a[np.abs(a) > 1e29] = np.nan          # Geosoft and ArcGIS dummy values
    return a

def load_stack(raster_dir, predictors, factor=1):
    if predictors is None:
        files = sorted(glob.glob(os.path.join(raster_dir, "*.tif")) +
                       glob.glob(os.path.join(raster_dir, "*.tiff")))
        names = [Path(f).stem for f in files]
    else:
        names = list(predictors.keys())
        files = [os.path.join(raster_dir, predictors[n]) for n in names]
    missing = [f for f in files if not os.path.exists(f)]
    if missing or not files:
        raise FileNotFoundError(f"Missing raster files: {missing or raster_dir}")
    with rasterio.open(files[0]) as ref:
        crs = ref.crs
        h, w = ref.height // factor, ref.width // factor
        transform = ref.transform * ref.transform.scale(ref.width / w, ref.height / h)
    arrs = []
    for f in files:
        with rasterio.open(f) as src:
            same = (src.crs == crs and src.width // factor == w and src.height // factor == h and
                    np.allclose(tuple(src.transform * src.transform.scale(src.width / w, src.height / h)),
                                tuple(transform)))
            if same:
                a = src.read(1, out_shape=(h, w),
                             resampling=Resampling.average if factor > 1 else Resampling.nearest)
                a = _clean(a, src.nodata)
            else:
                srcarr = _clean(src.read(1), src.nodata)
                a = np.full((h, w), np.nan, dtype="float32")
                reproject(srcarr, a, src_transform=src.transform, src_crs=src.crs,
                          dst_transform=transform, dst_crs=crs, src_nodata=np.nan,
                          dst_nodata=np.nan, resampling=Resampling.bilinear)
                print(f"  {Path(f).name}: resampled onto the reference grid")
        arrs.append(a)
    return names, np.stack(arrs), transform, crs

def cell_xy(r, c):
    return (transform.c + (c + 0.5) * transform.a + (r + 0.5) * transform.b,
            transform.f + (c + 0.5) * transform.d + (r + 0.5) * transform.e)


# ---- Stage 1.2  Load the points

def read_points(path):
    if str(path).lower().endswith(".csv"):
        df = pd.read_csv(path)
        g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[LABEL_X], df[LABEL_Y]),
                             crs=LABEL_CRS)
    else:
        g = gpd.read_file(path)
    if g.crs is None:
        if LABEL_CRS is None:
            print("WARNING: label file has no CRS. Assuming the raster CRS.")
            g = g.set_crs(crs)
        else:
            g = g.set_crs(LABEL_CRS)
    return g.to_crs(crs)

def select(g, query, what):
    if query is None:
        return g
    try:
        return g.query(query)
    except Exception as e:
        raise ValueError(f"{what} query '{query}' failed ({e}). Columns are {list(g.columns)}")

def points_to_cells(g, label):
    x = g.geometry.x.values / 1.0
    y = g.geometry.y.values / 1.0
    r, c = rasterio.transform.rowcol(transform, x, y)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    ok[ok] = mask[r[ok], c[ok]]
    if (~ok).sum():
        print(f"  {label}: {(~ok).sum()} of {len(ok)} points fall outside the valid raster area "
              f"and are dropped. Check the label CRS if this number is large.")
    flat = np.unique(r[ok] * W + c[ok])
    if len(flat) < ok.sum():
        print(f"  {label}: {ok.sum() - len(flat)} points share a cell with another point (merged).")
    return np.searchsorted(flat_idx, flat)        # positions into X_all


# ---- Stage 1.3  Background, scaling and spatial blocks

def make_folds(block_m):
    """Spatial folds from square blocks of side block_m. Negatives and sampled lows follow the fold
    of their block, blocks without occurrences are assigned round-robin. Returns None if fewer than 3
    occupied blocks. Output: folds, block of each occurrence, negative and low, fold of each
    negative and low, number of occupied blocks."""
    b = block_m / M_PER_UNIT
    bid = lambda xy: (np.floor((xy[:, 0] - x0) / b).astype(int) * 100000 +
                      np.floor((xy[:, 1] - y0) / b).astype(int))
    gp = bid(pos_xy); gn = bid(neg_xy) if N_NEG else np.array([], dtype=int)
    gl = bid(low_xy) if N_LOW else np.array([], dtype=int)
    nb = len(np.unique(gp)); k = min(N_FOLDS, nb)
    if k < 3:
        return None
    fl = list(GroupKFold(n_splits=k).split(gp, groups=gp))
    b2f = {bb: i for i, (_, te) in enumerate(fl) for bb in np.unique(gp[te])}
    for i, bb in enumerate([bb for bb in np.unique(np.r_[gn, gl]) if bb not in b2f]):
        b2f[bb] = i % k
    fn = np.array([b2f[bb] for bb in gn], dtype=int)
    flo = np.array([b2f[bb] for bb in gl], dtype=int)
    return fl, gp, gn, fn, nb, gl, flo


# ---- Stage 2.1  Model definitions

class OCSVM:
    way, uses_labels = "1. One-class", True
    def __init__(self, nu=0.2, gamma_mult=1.0):
        self.nu, self.gamma_mult = nu, gamma_mult
    def fit(self, Xp, Xbg, ctx=None):
        self.pca = PCA(n_components=OCSVM_PCA_VAR, random_state=RANDOM_STATE).fit(Xbg) if OCSVM_PCA_VAR else None
        Z = self.pca.transform(Xp) if self.pca else Xp
        self.m = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma_mult / Z.shape[1]).fit(Z)
        return self
    def score(self, X):
        return self.m.decision_function(self.pca.transform(X) if self.pca else X)

class GMMDensity:
    way, uses_labels = "1. One-class", True
    def fit(self, Xp, Xbg, ctx=None):
        best = None
        for k in range(1, min(GMM_MAX_COMPONENTS, max(1, len(Xp) // 15)) + 1):
            g = GaussianMixture(k, covariance_type="diag", reg_covar=1e-2, n_init=3,
                                random_state=RANDOM_STATE).fit(Xp)
            if best is None or g.bic(Xp) < best.bic(Xp):
                best = g
        self.m = best
        return self
    def score(self, X):
        return self.m.score_samples(X)

class BaggingPU:
    """Mordelet and Vert style bagging. Each bag trains a tree on all positives versus an equal-sized
    random draw of unlabeled cells. The score is the mean positive-class probability over bags."""
    way, uses_labels = "2. PU learning", True
    def fit(self, Xp, Xbg, ctx=None):
        r = np.random.default_rng(RANDOM_STATE)
        self.trees = []
        for t in range(PU_BAGS):
            u = Xbg[r.choice(len(Xbg), size=len(Xp), replace=True)]
            p = Xp[r.choice(len(Xp), size=len(Xp), replace=True)]
            tree = DecisionTreeClassifier(max_features="sqrt", min_samples_leaf=2,
                                          random_state=int(r.integers(1e9)))
            self.trees.append(tree.fit(np.r_[p, u], np.r_[np.ones(len(p)), np.zeros(len(u))]))
        return self
    def score(self, X):
        return np.mean([t.predict_proba(X)[:, 1] for t in self.trees], axis=0)

class ElkanNotoRF:
    """Elkan and Noto (2008). g(x)=P(labelled|x) from a random forest of positives versus unlabeled cells,
    Platt-calibrated on out-of-bag scores. c = mean g over positives (out-of-bag). P(y=1|x) = g(x)/c."""
    way, uses_labels = "2. PU learning", True
    def fit(self, Xp, Xbg, ctx=None):
        r = np.random.default_rng(RANDOM_STATE)
        U = Xbg[r.choice(len(Xbg), size=min(EN_UNLABELED, len(Xbg)), replace=False)]
        X = np.r_[Xp, U]; s = np.r_[np.ones(len(Xp)), np.zeros(len(U))]
        self.rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, oob_score=True,
                                         n_jobs=-1, random_state=RANDOM_STATE).fit(X, s)
        oob = np.nan_to_num(self.rf.oob_decision_function_[:, 1], nan=0.0)
        self.cal = LogisticRegression(C=1e6).fit(oob.reshape(-1, 1), s)
        g_oob = self.cal.predict_proba(oob.reshape(-1, 1))[:, 1]
        self.c = float(np.clip(g_oob[s == 1].mean(), 1e-6, 1.0))
        self.n_p, self.n_u = len(Xp), len(U)
        self.prior_area = self.n_p * (1 - self.c) / (self.c * self.n_u)   # deposit-like share of area
        return self
    def score(self, X):
        g = self.cal.predict_proba(self.rf.predict_proba(X)[:, 1].reshape(-1, 1))[:, 1]
        return np.clip(g / self.c, 0, 1)

class MaxEnt:
    way, uses_labels = "3. Presence-background", True
    def __init__(self, beta=1.0):
        self.beta = beta
    def fit(self, Xp, Xbg, ctx=None):
        r = np.random.default_rng(RANDOM_STATE)
        Bk = Xbg[r.choice(len(Xbg), size=min(MAXENT_BG, len(Xbg)), replace=False)]
        X = np.r_[Xp, Bk]; y = np.r_[np.ones(len(Xp)), np.zeros(len(Bk))]
        if HAVE_ELAPID:
            self.m = elapid.MaxentModel(feature_types=MAXENT_FEATURES, beta_multiplier=self.beta,
                                        n_cpus=max(1, (os.cpu_count() or 2) - 1),
                                        random_state=RANDOM_STATE).fit(X, y)
        else:   # IWLR equivalent (Fithian and Hastie 2013): linear + quadratic terms, heavy background weight
            self.lo, self.hi = X.min(0), X.max(0)
            self.m = LogisticRegression(penalty="l1", C=1.0 / self.beta, solver="liblinear", max_iter=2000)
            self.m.fit(self._f(X), y, sample_weight=np.r_[np.ones(len(Xp)), np.full(len(Bk), 100.0)])
        return self
    def _f(self, X):
        X = np.clip(X, self.lo, self.hi)
        return np.c_[X, X ** 2]
    def score(self, X):
        if HAVE_ELAPID:
            return np.asarray(self.m.predict(X)).ravel()
        return self.m.decision_function(self._f(X))

class IForest:
    way, uses_labels = "4. Unsupervised", False
    def fit(self, Xp, Xbg, ctx=None):
        self.m = IsolationForest(n_estimators=300, max_samples=256, n_jobs=-1,
                                 random_state=RANDOM_STATE).fit(Xbg)
        return self
    def score(self, X):
        return -self.m.score_samples(X)          # higher = more anomalous

class AutoEncoder:
    way, uses_labels = "4. Unsupervised", False
    def fit(self, Xp, Xbg, ctx=None):
        b = Xbg.shape[1]; z = max(2, b // 3); hdim = max(4, 2 * b)
        self.m = MLPRegressor(hidden_layer_sizes=(hdim, z, hdim), activation="tanh", alpha=1e-4,
                              max_iter=400, early_stopping=True, random_state=RANDOM_STATE).fit(Xbg, Xbg)
        return self
    def score(self, X):
        return np.mean((self.m.predict(X) - X) ** 2, axis=1)   # higher = poorly reconstructed

def _bench_negatives(Xp, Xbg, ctx):
    """Training-fold published random negatives when available, otherwise random cells farther than NEG_BUFFER_M
    from any training occurrence (one per occurrence)."""
    if ctx.get("Xneg") is not None:
        return ctx["Xneg"]
    if ctx.get("Xn") is not None and len(ctx["Xn"]) >= 5:
        return ctx["Xn"]
    d, _ = cKDTree(ctx["pos_xy"]).query(bg_train_xy)
    far = np.flatnonzero(d * M_PER_UNIT > NEG_BUFFER_M)
    r = np.random.default_rng(RANDOM_STATE)
    return Xbg[r.choice(far, size=min(len(Xp), len(far)), replace=False)]

class RFBenchmark:
    """Conventional supervised RF on occurrences versus the published random negatives."""
    way, uses_labels = "Benchmark", True
    def fit(self, Xp, Xbg, ctx):
        Xneg = _bench_negatives(Xp, Xbg, ctx)
        self.m = RandomForestClassifier(n_estimators=500, min_samples_leaf=1, n_jobs=-1,
                                        random_state=RANDOM_STATE)
        self.m.fit(np.r_[Xp, Xneg], np.r_[np.ones(len(Xp)), np.zeros(len(Xneg))])
        return self
    def score(self, X):
        return self.m.predict_proba(X)[:, 1]

class _TreeBenchmark:
    """Supervised benchmark on occurrences versus the published random negatives of the training folds."""
    way, uses_labels = "Benchmark", True
    def fit(self, Xp, Xbg, ctx):
        Xneg = _bench_negatives(Xp, Xbg, ctx)
        self.m = self._make().fit(np.r_[Xp, Xneg], np.r_[np.ones(len(Xp)), np.zeros(len(Xneg))])
        return self
    def score(self, X):
        return self.m.predict_proba(X)[:, 1]

class DTBenchmark(_TreeBenchmark):
    def _make(self):
        return DecisionTreeClassifier(random_state=RANDOM_STATE, **DT_PARAMS)

class KNNBenchmark(_TreeBenchmark):
    """K-nearest neighbours, as in the published Kibi model (fitted on standardised layers)."""
    def _make(self):
        return KNeighborsClassifier(**KNN_PARAMS)


# ---- Stage 2.2  Evaluation tools

def percentile_vs(s_pts, s_ref_sorted):
    lo = np.searchsorted(s_ref_sorted, s_pts, "left")
    hi = np.searchsorted(s_ref_sorted, s_pts, "right")
    return (lo + hi) / 2.0 / len(s_ref_sorted)

def boyce(p, width=0.1, step=0.01):
    """Continuous Boyce index (Hirzel et al. 2006) on percentiles. Expected frequency of a window is
    its width because area percentiles are uniform by construction."""
    lo = np.arange(0, 1 - width + 1e-9, step)
    ratio = np.array([np.mean((p >= a) & (p < a + width)) / width for a in lo])
    ok = np.isfinite(ratio)
    return spearmanr(lo[ok] + width / 2, ratio[ok])[0] if ok.sum() > 2 else np.nan

def block_boot(values, groups, func, n=N_BOOT, seed=RANDOM_STATE, return_dist=False):
    r = np.random.default_rng(seed); ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    out = []
    for _ in range(n):
        pick = np.concatenate([idx_by[g] for g in r.choice(ug, size=len(ug), replace=True)])
        out.append(func(values[pick]))
    out = np.asarray(out)
    return out if return_dist else np.nanpercentile(out, [2.5, 97.5])

def boot_p(dist):
    """Two-sided bootstrap p-value for a mean difference of zero (percentile method)."""
    dist = dist[np.isfinite(dist)]
    return float(min(1.0, 2 * min(np.mean(dist <= 0), np.mean(dist >= 0))))

def summarise(p, groups):
    a = 1 - p
    ci = block_boot(p, groups, np.mean)
    return {"AUC (presence-bg)": p.mean(), "AUC 95% CI low": ci[0], "AUC 95% CI high": ci[1],
            "Boyce index": boyce(p), "Captured in top 5% area": np.mean(a <= 0.05),
            "Captured in top 10% area": np.mean(a <= 0.10), "Captured in top 20% area": np.mean(a <= 0.20),
            "Area for 80% capture": np.quantile(a, 0.80)}

def tune(cls, grid, Xp_, g_, label, Xbg_=None, Xev_=None):
    """Inner spatial CV on the training occurrences only. Returns best params and the full table."""
    Xbg_ = Xbg if Xbg_ is None else Xbg_
    Xev_ = Xev if Xev_ is None else Xev_
    k = min(N_INNER, len(np.unique(g_)))
    inner = list(GroupKFold(n_splits=k).split(Xp_, groups=g_))
    rows = []
    for prm in grid:
        aucs = []
        for tr, te in inner:
            m = cls(**prm).fit(Xp_[tr], Xbg_)
            ref = np.sort(m.score(Xev_))
            aucs.append(percentile_vs(m.score(Xp_[te]), ref).mean())
        rows.append({**prm, "inner CV AUC": np.mean(aucs), "sd": np.std(aucs)})
    tab = pd.DataFrame(rows)
    best = grid[int(tab["inner CV AUC"].values.argmax())]
    return best, tab

def cv_eval(model_names, cols=None, fold_set=None, neg_override=None):
    """Spatial CV for a subset of models and predictor columns (same protocol as Section 7).
    fold_set = (folds, g_pos, fold_neg) to use other blocks. neg_override(k, tr) returns scaled negatives
    (all columns) for the benchmarks in fold k. Returns OOF percentiles of occurrences, negatives
    and sampled lows."""
    cols = np.arange(B) if cols is None else np.asarray(cols)
    fl, gp, fn, flo = fold_set if fold_set is not None else (folds, g_pos, fold_neg, fold_low)
    Xp_, Xbg_, Xev_ = Xp[:, cols], Xbg[:, cols], Xev[:, cols]
    Xn_ = Xn[:, cols] if N_NEG else Xn
    Xl_ = Xl[:, cols] if N_LOW else Xl
    o = {n: np.full(N_POS, np.nan) for n in model_names}
    on = {n: np.full(N_NEG, np.nan) for n in model_names}
    ol = {n: np.full(N_LOW, np.nan) for n in model_names}
    cache = {}
    for k, (tr, te) in enumerate(fl):
        te_neg = np.flatnonzero(fn == k) if N_NEG else np.array([], int)
        te_low = np.flatnonzero(flo == k) if N_LOW else np.array([], int)
        ctx = {"pos_xy": pos_xy[tr], "Xn": Xn_[fn != k] if N_NEG else None}
        if neg_override is not None:
            ctx["Xneg"] = neg_override(k, tr)[:, cols]
        for n in model_names:
            cls, grid = MODELS[n]
            if not cls.uses_labels:
                if n not in cache:
                    cache[n] = cls().fit(Xp_, Xbg_)
                m = cache[n]
            else:
                prm = tune(cls, grid, Xp_[tr], gp[tr], n, Xbg_, Xev_)[0] if grid else {}
                m = cls(**prm).fit(Xp_[tr], Xbg_, ctx)
            ref = np.sort(m.score(Xev_))
            o[n][te] = percentile_vs(m.score(Xp_[te]), ref)
            if len(te_neg):
                on[n][te_neg] = percentile_vs(m.score(Xn_[te_neg]), ref)
            if len(te_low):
                ol[n][te_low] = percentile_vs(m.score(Xl_[te_low]), ref)
    return o, on, ol


# ---- Stage 3.3b  Multiple-testing correction

# Multiplicity adjustment of the paired bootstrap p values across all comparisons in T4
def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out

def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    a = np.maximum.accumulate(p[o] * (n - np.arange(n))); out = np.empty(n); out[o] = np.minimum(a, 1); return out


# ---- Stage 4.1  Final models and map export

def predict_full(m):
    out = np.empty(N_CELLS, dtype="float32")
    for i in range(0, N_CELLS, CHUNK):
        out[i:i + CHUNK] = m.score(S(X_all[i:i + CHUNK]))
    return out

def to_grid(v):
    g = np.full(H * W, np.nan, dtype="float32"); g[flat_idx] = v
    return g.reshape(H, W)

def write_tif(path, v):
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=crs,
                transform=transform, nodata=np.nan, compress="deflate")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(to_grid(v), 1)


# ---- Stage 4.3  Fixed-area classes

def classify(p):
    return np.digitize(p, edges[1:-1])


# ---- Stage 4.4  Permutation importance

def auc_of(m, Xc):
    s = m.score(Xc); return percentile_vs(s[:N_POS], np.sort(s[N_POS:])).mean()


# ---- Stage 6.2  Validation against both negative sets

def roc_boot(pp, pn, gpos, gneg, n=N_BOOT, seed=RANDOM_STATE):
    blocks_all = np.unique(np.r_[gpos, gneg])
    ip = {b: np.flatnonzero(gpos == b) for b in blocks_all}
    ineg = {b: np.flatnonzero(gneg == b) for b in blocks_all}
    r = np.random.default_rng(seed); out = []
    for _ in range(n):
        bs = r.choice(blocks_all, size=len(blocks_all), replace=True)
        a = np.concatenate([ip[b] for b in bs]); c = np.concatenate([ineg[b] for b in bs])
        if len(a) > 2 and len(c) > 2:
            out.append(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(c))], np.r_[pp[a], pn[c]]))
        else:
            out.append(np.nan)                       # keeps draws aligned across models (paired)
    return np.array(out)


# ---- Stage 7.1  Module A. Negative-selection experiment

def make_learner(name, seed):
    if name == "KNN":
        return KNeighborsClassifier(**KNN_PARAMS)
    if name == "DT":
        return DecisionTreeClassifier(random_state=seed, **DT_PARAMS)
    return RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed)

def draw_neg(dist, r, n, seed):
    pool = np.flatnonzero(dist > r) if r > 0 else np.arange(len(dist))
    return np.random.default_rng(seed).choice(pool, size=min(n, len(pool)), replace=False)


# ---- Stage 7.2  Module B. Map stability and negative contamination

def top_mask(s, q=0.90):
    return s >= np.quantile(s, q)

def jacc(a, b):
    return np.sum(a & b) / max(np.sum(a | b), 1)


# ---- Stage 8.1a  Figure settings

def label_panels(fig, min_frac=0.3):
    """Put (a), (b), (c) ... in front of the title of every panel of a figure.

    Reading order is the usual one: left to right along the top row, then the next row down.
    Colour bars, switched-off (empty) panels and small inset axes are skipped, and a figure with
    a single panel is left unchanged. A letter that is already there is replaced, so running a
    cell twice never gives "(a) (a)".
    """
    fig.canvas.draw()                                      # fixes the final position of every panel
    axs = [a for a in fig.get_axes()
           if a.get_visible() and a.axison and a.get_label() != "<colorbar>" and not hasattr(a, "_colorbar")]
    if len(axs) < 2:
        return
    pos = {a: a.get_position() for a in axs}
    big = max(p.width * p.height for p in pos.values())
    axs = [a for a in axs if pos[a].width * pos[a].height >= min_frac * big]   # drop small insets
    if len(axs) < 2:
        return
    axs.sort(key=lambda a: -pos[a].y1)                     # top of the figure first
    tol = 0.5 * min(pos[a].height for a in axs)
    rows = []
    for a in axs:                                          # panels whose tops line up form one row
        if rows and abs(pos[rows[-1][0]].y1 - pos[a].y1) < tol:
            rows[-1].append(a)
        else:
            rows.append([a])
    order = [a for r in rows for a in sorted(r, key=lambda a: pos[a].x0)]
    for k, a in enumerate(order):
        lab = f"({ascii_lowercase[k]})"
        t = a.title if a.title.get_text() else (a._left_title if a._left_title.get_text() else None)
        if t is None:
            a.set_title(lab, loc="left", fontsize=10)
        else:
            t.set_text(lab + " " + re.sub(r"^\([a-z]\)\s*", "", t.get_text()))


# ---- Stage 8.3b  Reprojection and map-axis helpers

def to_ll(v, categorical=False):
    """Values on the valid cells -> grid in WGS 84 geographic coordinates."""
    src = to_grid(np.asarray(v, dtype="float32"))
    dst = np.full((dst_h, dst_w), np.nan, dtype="float32")
    reproject(src, dst, src_transform=transform, src_crs=crs, dst_transform=dst_tr, dst_crs=GEO,
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest)
    return dst

def pts_ll(xy):
    lon, lat = warp_xy(crs, GEO, list(xy[:, 0]), list(xy[:, 1]))
    return np.array(lon), np.array(lat)

# ---------- axis styling: DMS ticks, aspect, scale bar ----------
def _dms(v, axis):
    hemi = ("E" if v >= 0 else "W") if axis == "x" else ("N" if v >= 0 else "S")
    a = abs(v); d = int(a + 1e-9); m = int(round((a - d) * 60))
    if m == 60:
        d, m = d + 1, 0
    return f"{d}°{m}'0\"{hemi}"

def _geo_axes_base(ax, fs=7, scalebar=True, sb_km=10):
    ax.set_xlim(frame[0], frame[1]); ax.set_ylim(frame[2], frame[3])
    ax.set_aspect(1 / np.cos(np.deg2rad(MID_LAT)))
    loc = mticker.MultipleLocator(STEP_MIN / 60)
    ax.xaxis.set_major_locator(loc); ax.yaxis.set_major_locator(mticker.MultipleLocator(STEP_MIN / 60))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: _dms(v, "x")))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: _dms(v, "y")))
    ax.tick_params(labelsize=fs, direction="out")
    ax.tick_params(axis="y", labelrotation=90)
    for lab in ax.get_yticklabels():
        lab.set_verticalalignment("center")
    if scalebar:
        deg = sb_km / (111.32 * np.cos(np.deg2rad(MID_LAT)))
        x0 = frame[0] + 0.05 * (frame[1] - frame[0]); y0 = frame[2] + 0.05 * (frame[3] - frame[2])
        h = 0.012 * (frame[3] - frame[2])
        ax.add_patch(plt.Rectangle((x0, y0), deg / 2, h, fc="black", ec="black", lw=0.6, zorder=6))
        ax.add_patch(plt.Rectangle((x0 + deg / 2, y0), deg / 2, h, fc="white", ec="black", lw=0.6, zorder=6))
        for xv, t in [(x0, "0"), (x0 + deg / 2, f"{sb_km//2}"), (x0 + deg, f"{sb_km} km")]:
            ax.text(xv, y0 + 1.6 * h, t, ha="center", va="bottom", fontsize=fs - 0.5, zorder=6,
                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.3))

def occ(ax, s=8, marker="o", lw=0.5):
    ax.scatter(occ_lon, occ_lat, s=s, marker=marker, facecolor="white", edgecolor="black", lw=lw, zorder=5)


# ---- Stage 8.3b+  North arrow on every map

def north_arrow(ax, x=0.93, y=0.84, size=0.10, fs=7):
    """Half-black, half-white arrow with an N above it, in axes fractions (top-right corner,
    below any legend placed at the upper right)."""
    tip, base, half = (x, y), y - size, 0.30 * size
    notch = base + 0.25 * size
    kw = dict(transform=ax.transAxes, ec="black", lw=0.6, zorder=7, clip_on=False)
    ax.add_patch(Polygon([tip, (x - half, base), (x, notch)], closed=True, fc="black", **kw))
    ax.add_patch(Polygon([tip, (x + half, base), (x, notch)], closed=True, fc="white", **kw))
    ax.text(x, y + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=fs + 1, fontweight="bold", zorder=7)

def geo_axes(ax, fs=7, scalebar=True, sb_km=10, north=True):
    _geo_axes_base(ax, fs=fs, scalebar=scalebar, sb_km=sb_km)
    if north:
        north_arrow(ax, fs=fs)


# ==================================================================================================
# STAGES (run in this order; each one uses the results of the stages before it)
# ==================================================================================================


def stage_0_2_libraries_plot_style():
    """Stage 0.2. Libraries and plot style

    What it does : imports numpy, pandas, scikit-learn, rasterio, geopandas and matplotlib, creates OUT_DIR with its
    tables/, figures/, rasters/ and targets/ subfolders, and sets the random seed and figure style.
    Produces     : the shared random generator `rng` and the output path `OUT`.
    """
    global elapid, HAVE_ELAPID, OUT, sub, rng, T0
    try:
        import elapid
        HAVE_ELAPID = True
    except ImportError:
        HAVE_ELAPID = False
        print("elapid not installed (pip install elapid). MaxEnt falls back to the "
              "infinitely weighted logistic regression formulation.")

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8, "figure.dpi": 110, "savefig.dpi": FIG_DPI,
        "axes.edgecolor": "black", "axes.linewidth": 0.8,
    })

    OUT = Path(OUT_DIR)
    for sub in ["figures", "tables", "rasters"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)
    T0 = time.time()
    print("Output folder:", OUT.resolve())



def stage_1_1_load_evidential_layers():
    """Stage 1.1. Load the evidential layers

    What it does : reads every raster in PREDICTORS, aligns it to the reference grid and keeps cells where all layers
    have data.
    Produces     : X_all (one row per valid cell, one column per layer), the grid geometry (transform, crs, H, W)
    and the index of valid cells (flat_idx).
    Check        : the printed number of valid cells and the list of layer names.
    """
    global names, stack, transform, crs, B, H, W, mask, bnd, inside, lat0, M_PER_UNIT, CELL_AREA_KM2, \
           flat_idx, X_all, rows_all, cols_all, N_CELLS, desc
    names, stack, transform, crs = load_stack(RASTER_DIR, PREDICTORS, RESAMPLE_FACTOR)
    B, H, W = stack.shape
    mask = np.all(np.isfinite(stack), axis=0)

    if BOUNDARY_FILE:
        bnd = gpd.read_file(BOUNDARY_FILE).to_crs(crs)
        inside = rasterize([(g, 1) for g in bnd.geometry], out_shape=(H, W),
                           transform=transform, fill=0, dtype="uint8").astype(bool)
        mask &= inside

    if crs is None:
        raise ValueError("The rasters have no CRS. Assign one in ArcGIS or Oasis Montaj before running.")
    if crs.is_geographic:
        lat0 = transform.f + transform.e * H / 2
        M_PER_UNIT = 111320.0 * np.cos(np.deg2rad(lat0))
        print("WARNING: geographic CRS. Distances and areas use a flat-earth approximation. "
              "A projected CRS (e.g. EPSG:32630) is recommended.")
    else:
        M_PER_UNIT = 1.0
    CELL_AREA_KM2 = abs(transform.a * transform.e - transform.b * transform.d) * M_PER_UNIT ** 2 / 1e6

    flat_idx = np.flatnonzero(mask.ravel())          # sorted flat indices of valid cells
    X_all = stack.reshape(B, -1)[:, flat_idx].T.astype("float32")
    rows_all, cols_all = np.divmod(flat_idx, W)
    N_CELLS = len(flat_idx)
    del stack

    print(f"{B} predictors: {names}")
    print(f"Grid {H} x {W}, CRS {crs.to_string()}, cell area {CELL_AREA_KM2*1e6:.1f} m2")
    print(f"Valid cells: {N_CELLS:,}  ({N_CELLS*CELL_AREA_KM2:.1f} km2)")
    desc = pd.DataFrame(X_all, columns=names).describe(percentiles=[.05, .5, .95]).T
    desc.to_csv(OUT / "tables" / "T0_predictor_summary.csv")
    desc.round(3)



def stage_1_2_load_points():
    """Stage 1.2. Load the points

    What it does : reads the label file, selects the occurrences, sampled lows and published random negatives, and maps each point to its
    grid cell (duplicates in one cell are merged).
    Produces     : pos_ids (occurrence cells), neg_ids (published random negatives), low_ids (sampled lows), their coordinates pos_xy and neg_xy,
    and the layer values Xp (occurrences) and Xn (published random negatives).
    """
    global geo_pts, known_pts, _au, _v, pos_src, pos_ids, neg_ids, low_ids, N_POS, N_NEG, N_LOW, pos_xy, \
           neg_xy, low_xy, d_low_occ
    geo_pts = read_points(GEOCHEM_FILE)
    print(f"Geochemical sites in {Path(GEOCHEM_FILE).name}: {len(geo_pts)}")
    if POSITIVE_FILE:                                  # known occurrences from their own file
        known_pts = read_points(POSITIVE_FILE)
        print(f"Known gold occurrences in {Path(POSITIVE_FILE).name}: {len(known_pts)} points")
        _au = next((c_ for c_ in known_pts.columns if c_.lower().startswith("au")), None)
        if _au is not None:
            _v = pd.to_numeric(known_pts[_au], errors="coerce")
            print(f"  {_au} at the known occurrences: min {_v.min():g}, median {_v.median():g}, max {_v.max():g}")
        pos_src = select(known_pts, POSITIVE_QUERY, "Positive")
    else:                                              # fall back to a threshold on the soil-sample file
        pos_src = select(geo_pts, POSITIVE_QUERY, "Positive")
    pos_ids = points_to_cells(pos_src, "Gold occurrences")
    neg_ids = (points_to_cells(select(read_points(STERILE_FILE), STERILE_QUERY, "Published random negatives"), NEG_LABEL)
               if STERILE_FILE and STERILE_QUERY else np.array([], dtype=int))
    neg_ids = np.setdiff1d(neg_ids, pos_ids)
    neg_ids = np.sort(np.random.default_rng(RANDOM_STATE).choice(neg_ids, size=min(len(neg_ids), len(pos_ids)), replace=False))
    low_ids = (points_to_cells(select(geo_pts, LOW_QUERY, "Sampled low"), "Sampled gold lows")
               if LOW_QUERY else np.array([], dtype=int))
    low_ids = np.setdiff1d(low_ids, pos_ids)          # a cell holding any occurrence counts as positive
    N_POS, N_NEG, N_LOW = len(pos_ids), len(neg_ids), len(low_ids)
    print(f"Gold-occurrence cells used: {N_POS}")
    print(f"{NEG_LABEL} (benchmark negatives and held-out validation): {N_NEG} cells")
    print(f"Sampled-low cells (independent validation only): {N_LOW}")
    if N_POS < 15:
        raise ValueError("Fewer than 15 occurrence cells. One-class evaluation would be unreliable.")

    pos_xy = np.c_[cell_xy(rows_all[pos_ids], cols_all[pos_ids])]
    neg_xy = np.c_[cell_xy(rows_all[neg_ids], cols_all[neg_ids])] if N_NEG else np.empty((0, 2))
    low_xy = np.c_[cell_xy(rows_all[low_ids], cols_all[low_ids])] if N_LOW else np.empty((0, 2))
    d_low_occ = cKDTree(pos_xy).query(low_xy)[0] * M_PER_UNIT if N_LOW else np.array([])



def stage_1_3_background_scaling_spatial_blocks():
    """Stage 1.3. Background, scaling and spatial blocks

    What it does : draws the two background samples, standardises all layers and builds the five spatial folds.
    Produces     : Xbg, Xev (scaled background samples), the scaler S, the block id of every occurrence (g_pos) and
    the list of folds. The fold map itself is drawn in Stage 8 (Fig. 4).
    Check        : the printed number of occupied blocks (at least 5) and of occurrence cells per fold.
    """
    global cand, perm, n_tr, bg_train, bg_eval, bg_train_xy, scaler, S, Xp, Xn, Xbg, Xev, Xl, x0, y0, \
           res, folds, g_pos, g_neg, fold_neg, n_blocks, g_low, fold_low, K, _
    cand = np.setdiff1d(np.arange(N_CELLS), np.r_[pos_ids, neg_ids, low_ids])
    perm = rng.permutation(cand)
    n_tr = min(N_BG_TRAIN, len(perm) // 2)
    bg_train = perm[:n_tr]
    bg_eval = perm[n_tr:n_tr + min(N_BG_EVAL, len(perm) - n_tr)]
    bg_train_xy = np.c_[cell_xy(rows_all[bg_train], cols_all[bg_train])]

    scaler = StandardScaler().fit(X_all[bg_train])
    S = lambda A: scaler.transform(A).astype("float32")
    Xp = S(X_all[pos_ids]); Xn = S(X_all[neg_ids]) if N_NEG else np.empty((0, B), "float32")

    Xbg = S(X_all[bg_train]); Xev = S(X_all[bg_eval])

    Xl = S(X_all[low_ids]) if N_LOW else np.empty((0, B), "float32")

    x0, y0 = cell_xy(rows_all.min(), cols_all.min())

    res = make_folds(BLOCK_SIZE_M)
    if res is None:
        raise ValueError("Fewer than 3 occupied blocks. Reduce BLOCK_SIZE_M.")
    folds, g_pos, g_neg, fold_neg, n_blocks, g_low, fold_low = res
    K = len(folds)
    if K < N_FOLDS:
        print(f"WARNING: only {n_blocks} occupied blocks, using {K} folds. Consider a smaller BLOCK_SIZE_M.")

    print(f"{n_blocks} occupied blocks of {BLOCK_SIZE_M/1000:.1f} km, {K} spatial folds")
    print("Held-out occurrences per fold:", [len(te) for _, te in folds])
    if N_NEG:
        print(f"Held-out {NEG_LABEL.lower()} per fold:", [int((fold_neg == k).sum()) for k in range(K)])
    if N_LOW:
        print("Held-out sampled lows per fold:", [int((fold_low == k).sum()) for k in range(K)])

    # A sample of cells is drawn (and discarded) here, as in the run behind the manuscript, so that every
    # later random draw, and therefore every published number, is reproduced exactly.
    _ = rng.choice(N_CELLS, size=min(60000, N_CELLS), replace=False)



def stage_2_1_model_definitions():
    """Stage 2.1. Model definitions

    What it does : defines the ten model classes and the search grids for tuning.
    Produces     : MODELS (name -> class and grid), BENCH (the three benchmarks), POS_ONLY (the seven negative-free models)
    and LABEL_MODELS (the five negative-free models that use the occurrences).
    """
    global MODELS, LABEL_MODELS, BENCH, POS_ONLY
    MODELS = {   # name: (class, hyper-parameter grid or None)
        "OC-SVM":        (OCSVM, [{"nu": n, "gamma_mult": g} for n in OCSVM_NU for g in OCSVM_GAMMA]),
        "GMM density":   (GMMDensity, None),
        "Bagging-PU":    (BaggingPU, None),
        "Elkan-Noto RF": (ElkanNotoRF, None),
        "MaxEnt":        (MaxEnt, [{"beta": b} for b in MAXENT_BETA]),
        "Isolation Forest": (IForest, None),
        "Autoencoder":   (AutoEncoder, None),
        "DT benchmark":  (DTBenchmark, None),
        "KNN benchmark": (KNNBenchmark, None),
        "RF benchmark":  (RFBenchmark, None),
    }
    LABEL_MODELS = [n for n, (c, _) in MODELS.items() if c.uses_labels and c.way != "Benchmark"]
    BENCH        = [n for n, (c, _) in MODELS.items() if c.way == "Benchmark"]
    POS_ONLY     = [n for n in MODELS if n not in BENCH]          # the seven negative-free models
    assert BASELINE in BENCH
    print("MaxEnt backend:", "elapid " + elapid.__version__ if HAVE_ELAPID else "IWLR fallback")



def stage_3_1_spatial_cross_validation():
    """Stage 3.1. Spatial cross-validation

    What it does : trains and scores every model in each of the five spatial folds.
    Produces     : oof (held-out percentile of every occurrence for every model), oof_neg and oof_low (the same for the published
    random negatives and the sampled lows), fold AUCs (T1) and the settings chosen in each fold (T2).
    Time         : the slowest cell of the core analysis (several minutes).
    """
    global oof, oof_neg, oof_low, fold_rows, chosen, unsup, n, cls, grid, t, k, tr, te, t_fold, ctx, \
           te_neg, te_low, cons_te, cons_ev, cons_neg, cons_low, m, prm, _, s_ev, ref, p_te, fold_tab
    oof = {n: np.full(N_POS, np.nan) for n in list(MODELS) + ["Consensus"]}
    oof_neg = {n: np.full(N_NEG, np.nan) for n in oof}
    oof_low = {n: np.full(N_LOW, np.nan) for n in oof}
    fold_rows, chosen = [], []
    unsup = {}
    for n, (cls, grid) in MODELS.items():
        if not cls.uses_labels:
            t = time.time(); unsup[n] = cls().fit(Xp, Xbg)
            print(f"{n} fitted once ({time.time()-t:.1f}s)")

    for k, (tr, te) in enumerate(folds):
        t_fold = time.time()
        ctx = {"pos_xy": pos_xy[tr], "Xn": Xn[fold_neg != k] if N_NEG else None}
        te_neg = np.flatnonzero(fold_neg == k) if N_NEG else np.array([], int)
        te_low = np.flatnonzero(fold_low == k) if N_LOW else np.array([], int)
        cons_te, cons_ev, cons_neg, cons_low = [], [], [], []
        for n, (cls, grid) in MODELS.items():
            if not cls.uses_labels:
                m = unsup[n]
            else:
                prm = {}
                if grid:
                    prm, _ = tune(cls, grid, Xp[tr], g_pos[tr], n)
                    chosen.append({"fold": k + 1, "model": n, **prm})
                m = cls(**prm).fit(Xp[tr], Xbg, ctx)
            s_ev = m.score(Xev); ref = np.sort(s_ev)
            p_te = percentile_vs(m.score(Xp[te]), ref)
            oof[n][te] = p_te
            if len(te_neg):
                oof_neg[n][te_neg] = percentile_vs(m.score(Xn[te_neg]), ref)
            if len(te_low):
                oof_low[n][te_low] = percentile_vs(m.score(Xl[te_low]), ref)
            fold_rows.append({"fold": k + 1, "model": n, "n held out": len(te), "AUC": p_te.mean()})
            if n in LABEL_MODELS:
                cons_te.append(p_te); cons_ev.append(percentile_vs(s_ev, ref))
                if len(te_neg): cons_neg.append(oof_neg[n][te_neg])
                if len(te_low): cons_low.append(oof_low[n][te_low])
        ref = np.sort(np.mean(cons_ev, axis=0))
        oof["Consensus"][te] = percentile_vs(np.mean(cons_te, axis=0), ref)
        if len(te_neg):
            oof_neg["Consensus"][te_neg] = percentile_vs(np.mean(cons_neg, axis=0), ref)
        if len(te_low):
            oof_low["Consensus"][te_low] = percentile_vs(np.mean(cons_low, axis=0), ref)
        fold_rows.append({"fold": k + 1, "model": "Consensus", "n held out": len(te),
                          "AUC": oof["Consensus"][te].mean()})
        print(f"Fold {k+1}/{K} done in {time.time()-t_fold:.0f}s")

    fold_tab = pd.DataFrame(fold_rows)
    fold_tab.to_csv(OUT / "tables" / "T1_fold_AUC.csv", index=False)
    if chosen:
        pd.DataFrame(chosen).to_csv(OUT / "tables" / "T2_nested_selected_hyperparameters.csv", index=False)
        display(pd.DataFrame(chosen))
    pd.DataFrame(oof).assign(x=pos_xy[:, 0], y=pos_xy[:, 1], block=g_pos).to_csv(
        OUT / "tables" / "oof_occurrence_percentiles.csv", index=False)



def stage_3_2a_maxent_setting_sensitivity():
    """Stage 3.2a. MaxEnt setting sensitivity

    What it does : repeats the inner spatial cross-validation of MaxEnt for every regularisation value beta.
    """
    global _, tab_me, tab_oc
    _, tab_me = tune(MaxEnt, MODELS["MaxEnt"][1], Xp, g_pos, "MaxEnt")
    _, tab_oc = tune(OCSVM, MODELS["OC-SVM"][1], Xp, g_pos, "OC-SVM")
    display(tab_me.round(4))
    display(tab_oc.pivot(index="nu", columns="gamma_mult", values="inner CV AUC").round(3))



def stage_3_2b_save_sensitivity_tables():
    """Stage 3.2b. Save the sensitivity tables

    What it does : repeats the check for the one-class SVM (every nu and kernel width) and saves both tables.
    Produces     : T2a_MaxEnt_beta_sensitivity.csv and T2b_OCSVM_nu_gamma_sensitivity.csv.
    """
    global _, tab_me, tab_oc, oc_grid
    # Hyper-parameter sensitivity on all occurrence cells (inner spatial CV, widened grids)
    _, tab_me = tune(MaxEnt, MODELS["MaxEnt"][1], Xp, g_pos, "MaxEnt")
    _, tab_oc = tune(OCSVM, MODELS["OC-SVM"][1], Xp, g_pos, "OC-SVM")
    oc_grid = tab_oc.pivot(index="nu", columns="gamma_mult", values="inner CV AUC")

    tab_me.to_csv(OUT / "tables" / "T2a_MaxEnt_beta_sensitivity.csv", index=False)
    oc_grid.to_csv(OUT / "tables" / "T2b_OCSVM_nu_gamma_sensitivity.csv")

    print("MaxEnt: inner spatial-CV AUC by regularisation multiplier (beta)")
    display(tab_me.round(4))
    print("OC-SVM: inner spatial-CV AUC by nu (rows) and kernel width multiplier (columns)")
    display(oc_grid.round(3))



def stage_3_3a_performance_table_paired_tests():
    """Stage 3.3a. Performance table and paired tests

    What it does : summarises the held-out results of every model and compares each model with each benchmark.
    Produces     : perf and T3_performance_spatialCV.csv, T4_paired_vs_benchmarks.csv.
    """
    global way_of, rows, n, p, d, perf, prow, bname, base, dist, paired
    way_of = {n: MODELS[n][0].way for n in MODELS}; way_of["Consensus"] = "Consensus"

    rows = []
    for n, p in oof.items():
        d = {"Way": way_of[n], "Model": n, **summarise(p, g_pos)}
        if N_LOW:
            d["AUC vs sampled lows"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_LOW)], np.r_[p, oof_low[n]])
        if N_NEG:
            d[f"AUC vs {NEG_LABEL.lower()}"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_NEG)], np.r_[p, oof_neg[n]])
        d["Fold AUC sd"] = fold_tab.query("model == @n")["AUC"].std()
        rows.append(d)
    perf = pd.DataFrame(rows)
    perf.to_csv(OUT / "tables" / "T3_performance_spatialCV.csv", index=False)

    prow = []
    for bname in BENCH:
        base = oof[bname]
        for n, p in oof.items():
            if n == bname:
                continue
            dist = block_boot(p - base, g_pos, np.mean, return_dist=True)
            prow.append({"Benchmark": bname, "Model": n, "AUC difference": (p - base).mean(),
                         "95% CI low": np.nanpercentile(dist, 2.5), "95% CI high": np.nanpercentile(dist, 97.5),
                         "Bootstrap p": boot_p(dist)})
    paired = pd.DataFrame(prow)
    paired.to_csv(OUT / "tables" / "T4_paired_vs_benchmarks.csv", index=False)
    display(perf.round(3))
    display(paired[paired.Benchmark == BASELINE].round(3))
    print(f"Full paired table (all {len(BENCH)} benchmarks) saved to T4. {len(prow)} comparisons in total, "
          f"so read individual p-values with care.")



def stage_3_3b_multiple_testing_correction():
    """Stage 3.3b. Multiple-testing correction

    What it does : defines bh and holm (Benjamini and Hochberg, and Holm corrections for multiple tests) and adds the
    adjusted values to the paired comparisons (T4). Later stages reuse bh and holm.
    """
    global pmin
    pmin = 1.0 / N_BOOT                       # a bootstrap p of 0 is reported as below 1 / N_BOOT
    paired["BH q"] = bh(paired["Bootstrap p"].clip(lower=pmin))
    paired["Holm p"] = holm(paired["Bootstrap p"].clip(lower=pmin))
    paired.to_csv(OUT / "tables" / "T4_paired_vs_benchmarks.csv", index=False)
    display(paired.round(3))



def stage_3_4a_where_do_sampled_lows_sit():
    """Stage 3.4a. Where do sampled lows sit? (optional, skipped when LOW_QUERY is None)
    """
    global roc_auc_score, show_m, bins, lab, cat, res
    if N_LOW:
        from sklearn.metrics import roc_auc_score
        show_m = ["Bagging-PU", "MaxEnt"] + BENCH + ["Consensus", "Isolation Forest"]

        # 1. Where do the sampled lows sit in the area ranking? (0.5 = typical cell, 1 = top of the map)
        print("Mean area percentile (held out)")
        display(pd.DataFrame({n: {"Occurrences": np.mean(oof[n]),
                                  "Sampled lows": np.nanmean(oof_low[n]),
                                  NEG_LABEL: np.nanmean(oof_neg[n])} for n in show_m}).T.round(3))

        # 2. Does discrimination improve for lows farther from any occurrence?
        bins = [0, 500, 1000, 2000, 5000, 1e9]
        lab = ["<0.5 km", "0.5-1 km", "1-2 km", "2-5 km", ">5 km"]
        cat = pd.cut(d_low_occ, bins, labels=lab, right=False)
        print("Sampled-low cells per distance band:", pd.Series(cat).value_counts().reindex(lab).to_dict())
        res = {n: {b: roc_auc_score(np.r_[np.ones(N_POS), np.zeros((cat == b).sum())],
                                    np.r_[oof[n], oof_low[n][cat == b]])
                   for b in lab if (cat == b).sum() >= 10} for n in show_m}
        print("AUC vs sampled lows, by distance of the low from the nearest occurrence")
        display(pd.DataFrame(res).round(3))
    else:
        print("Skipped: N_LOW is false.")



def stage_3_4b_summary_sampled_lows():
    """Stage 3.4b. Summary of sampled lows (optional, skipped when LOW_QUERY is None)
    """
    if N_LOW:
        pd.DataFrame({n: {"Occurrences": np.mean(oof[n]), "Sampled lows": np.nanmean(oof_low[n]),
                          NEG_LABEL: np.nanmean(oof_neg[n])} for n in show_m}).T.to_csv(
            OUT / "tables" / "T3a_mean_area_percentile_by_point_set.csv")
        pd.DataFrame(res).to_csv(OUT / "tables" / "T3b_AUC_vs_sampled_lows_by_distance.csv")
    else:
        print("Skipped: N_LOW is false.")



def stage_4_1_final_models_map_export():
    """Stage 4.1. Final models and map export

    What it does : refits every model on all occurrences, predicts every cell, converts scores to area percentiles and
    writes the GeoTIFFs to OUT/rasters.
    Produces     : final (fitted models), pct_full (percentile of every cell for every model), agree (agreement count)
    and the helper functions to_grid and write_tif.
    """
    global final, pct_full, tune_tabs, ctx_all, n, cls, grid, t, prm, tab, s, slug, agree
    final, pct_full, tune_tabs = {}, {}, {}
    ctx_all = {"pos_xy": pos_xy, "Xn": Xn if N_NEG else None}
    for n, (cls, grid) in MODELS.items():
        t = time.time(); prm = {}
        if grid:
            prm, tab = tune(cls, grid, Xp, g_pos, n)
            tune_tabs[n] = tab; tab.to_csv(OUT / "tables" / f"T5_sensitivity_{n.replace(' ', '_')}.csv", index=False)
        final[n] = unsup[n] if n in unsup else cls(**prm).fit(Xp, Xbg, ctx_all)
        s = predict_full(final[n])
        pct_full[n] = (rankdata(s, method="average") / N_CELLS).astype("float32")
        slug = n.replace(" ", "_").replace("-", "")
        write_tif(OUT / "rasters" / f"{AREA_SLUG}_{slug}_score.tif", s)
        write_tif(OUT / "rasters" / f"{AREA_SLUG}_{slug}_percentile.tif", pct_full[n])
        print(f"{n:17s} {json.dumps(prm):40s} mapped in {time.time()-t:.0f}s")

    pct_full["Consensus"] = (rankdata(np.mean([pct_full[n] for n in LABEL_MODELS], axis=0)) / N_CELLS).astype("float32")
    agree = np.sum([pct_full[n] >= AGREE_TOP for n in POS_ONLY], axis=0).astype("float32")
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_Consensus_percentile.tif", pct_full["Consensus"])
    display(write_tif(OUT / "rasters" / f"{AREA_SLUG}_agreement_count_top{int(round((1-AGREE_TOP)*100))}pct.tif", agree))



def stage_4_2_map_extent_correlation_between_maps():
    """Stage 4.2. Map extent and correlation between maps

    What it does : stores the map extent (ext) and the list of maps (show), then computes the rank correlation between
    every pair of maps.
    Produces     : T6_map_correlation_spearman.csv.
    """
    global ext, show, sub, corr
    ext = [transform.c, transform.c + transform.a * W, transform.f + transform.e * H, transform.f]
    show = list(MODELS) + ["Consensus"]

    sub = rng.choice(N_CELLS, size=min(50000, N_CELLS), replace=False)
    corr = pd.DataFrame({n: pct_full[n][sub] for n in show}).corr(method="spearman")
    corr.to_csv(OUT / "tables" / "T6_map_correlation_spearman.csv")



def stage_4_3_fixed_area_classes():
    """Stage 4.3. Fixed-area classes

    What it does : classifies every map into the five area classes and counts the occurrences in each.
    Produces     : T7_class_capture.csv.
    """
    global labels, edges, area_cls, crow, n, ho, fit, c, cls_tab
    labels = ["Very low", "Low", "Moderate", "High", "Very high"]
    edges = [0] + list(CLASS_BREAKS) + [1.0000001]
    area_cls = np.bincount(classify(pct_full["OC-SVM"]), minlength=5) * CELL_AREA_KM2
    crow = []
    for n in show:
        ho = np.bincount(classify(oof[n]), minlength=5)
        fit = np.bincount(classify(pct_full[n][pos_ids]), minlength=5)
        for c in range(5):
            crow.append({"Model": n, "Class": labels[c],
                         "Area share (%)": round((min(edges[c + 1], 1.0) - edges[c]) * 100, 1),
                         "Area (km2)": area_cls[c], "Held-out occurrences": ho[c],
                         "Held-out %": 100 * ho[c] / N_POS, "Fit occurrences": fit[c]})
    cls_tab = pd.DataFrame(crow)
    cls_tab.to_csv(OUT / "tables" / "T7_class_capture.csv", index=False)
    cls_tab.pivot(index="Model", columns="Class", values="Held-out %")[labels].round(1)



def stage_4_4_permutation_importance():
    """Stage 4.4. Permutation importance

    What it does : measures how much each model's AUC falls when each layer is shuffled.
    Produces     : imp and T8_permutation_importance.csv (drawn in Stage 8, Fig. 13).
    """
    global ev_sub, Xcomb, imp, n, m, base_auc, drops, j, d, rpt, Xc
    ev_sub = Xev[rng.choice(len(Xev), size=min(PI_BG, len(Xev)), replace=False)]
    Xcomb = np.r_[Xp, ev_sub]
    imp = {}
    for n, m in final.items():
        base_auc = auc_of(m, Xcomb); drops = []
        for j in range(B):
            d = []
            for rpt in range(PI_REPEATS):
                Xc = Xcomb.copy(); Xc[:, j] = rng.permutation(Xc[:, j]); d.append(base_auc - auc_of(m, Xc))
            drops.append(np.mean(d))
        imp[n] = drops
    imp = pd.DataFrame(imp, index=names)
    imp.to_csv(OUT / "tables" / "T8_permutation_importance.csv")
    imp.round(3)



def stage_4_5_label_frequency_implied_share_prospective():
    """Stage 4.5. Label frequency and implied share of prospective ground

    What it does : prints c and the implied upper bound on the share of the map that resembles the occurrences.
    """
    global en
    en = final["Elkan-Noto RF"]
    print(f"Label frequency c = P(labelled | deposit-like cell) = {en.c:.3f}")
    print(f"Implied deposit-like share of the study area (upper bound) = {en.prior_area*100:.2f}% "
          f"(about {en.prior_area*N_CELLS*CELL_AREA_KM2:.1f} km2)")
    print("Caveats. (1) When occurrences and background overlap in feature space, the out-of-bag mean of g over "
          "occurrences underestimates c, so this share is an upper bound rather than an estimate. "
          "(2) It assumes known occurrences are a random sample of all deposit-like cells (the SCAR assumption), "
          "which exploration bias usually violates. Report c and the ranking, not the share, as results.")



def stage_4_6a_uncertainty_mess():
    """Stage 4.6a. Uncertainty and MESS

    What it does : computes the cross-method standard deviation (unc) and the MESS surface (mess), writes both as
    GeoTIFFs and records which layer is most often out of range.
    Produces     : T9_MESS_most_dissimilar_variable.csv (maps drawn in Stage 8, Fig. 14).
    """
    global unc_models, _mean, n, unc, ref_occ, mess, mod_var, j, s_, mn, mx, rj, i, v, f, sim, seg, \
           segv, upd, novel, mod_tab
    unc_models = list(POS_ONLY)
    _mean = np.zeros(N_CELLS, "float64")
    for n in unc_models:
        _mean += pct_full[n]
    _mean /= len(unc_models)
    unc = np.zeros(N_CELLS, "float64")
    for n in unc_models:
        unc += (pct_full[n] - _mean) ** 2
    unc = np.sqrt(unc / len(unc_models)).astype("float32"); del _mean

    write_tif(OUT / "rasters" / f"{AREA_SLUG}_crossmethod_SD.tif", unc)

    ref_occ = X_all[pos_ids]
    mess = np.full(N_CELLS, np.inf, dtype="float32")
    mod_var = np.zeros(N_CELLS, dtype="int16")          # most dissimilar variable
    for j in range(B):
        s_ = np.sort(ref_occ[:, j]); mn, mx = s_[0], s_[-1]; rj = (mx - mn) if mx > mn else 1.0
        for i in range(0, N_CELLS, CHUNK):
            v = X_all[i:i + CHUNK, j]
            f = 100.0 * np.searchsorted(s_, v, "left") / len(s_)
            sim = np.where(f == 0, (v - mn) / rj * 100, np.where(f <= 50, 2 * f,
                  np.where(f < 100, 2 * (100 - f), (mx - v) / rj * 100))).astype("float32")
            seg = mess[i:i + CHUNK]; segv = mod_var[i:i + CHUNK]
            upd = sim < seg
            seg[upd] = sim[upd]; segv[upd] = j
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_MESS.tif", mess)
    novel = mess < 0
    print(f"Cells outside the occurrence envelope (MESS < 0): {novel.mean()*100:.1f}% of the area")
    mod_tab = (pd.Series(np.array(names)[mod_var[novel]]).value_counts(normalize=True) * 100).round(1)
    mod_tab.rename("Share of novel cells (%)").to_csv(OUT / "tables" / "T9_MESS_most_dissimilar_variable.csv")
    print("Most dissimilar variable in novel cells (%):"); print(mod_tab.to_string())



def stage_4_6b_extrapolation_prospectivity_class():
    """Stage 4.6b. Extrapolation by prospectivity class

    What it does : prints the share of each consensus class that lies outside the occurrence envelope.
    """
    global pc, lab, lo, hi, sel
    pc = pct_full["Consensus"]
    for lab, lo, hi in [("Very low", 0, .60), ("Low", .60, .80), ("Moderate", .80, .90),
                        ("High", .90, .95), ("Very high", .95, 1.01)]:
        sel = (pc >= lo) & (pc < hi)
        print(f"{lab:10s} {100 * novel[sel].mean():5.1f}% of the class lies outside the occurrence envelope")



def stage_4_7a_geology_prospective_ground():
    """Stage 4.7a. Geology of the prospective ground

    What it does : rasterises the geology onto the grid, cross-tabulates units against prospectivity classes and computes
    enrichment and Cramer's V.
    Produces     : geo_full (unit code of every cell), unit_names, cls_full (consensus class of every cell), geo_tab
    and T10_geology_vs_prospectivity.csv
    (drawn in Stage 8, Fig. S5).
    """
    global cls_full, hv, vh, AREA_KM2, geo_full, unit_names, _labels, gs, gsrc, gnod, gdst, vat, lut, \
           t_, codes, units, remap, geo, code, shapes, ggrid, _nolab, n_un, gdf_, g, idx_u, occ_u, \
           geo_tab, sub, ct, chi2, cramer_v
    cls_full = np.digitize(pct_full[TARGET_MAP], CLASS_BREAKS).astype("int8")      # 0 VL ... 4 VH
    hv = cls_full >= 3; vh = cls_full == 4

    AREA_KM2 = N_CELLS * CELL_AREA_KM2
    geo_full, unit_names = None, None
    _labels = globals().get("GEOLOGY_LABELS", {}) or {}                           # optional display names

    if GEOLOGY_FILE and str(GEOLOGY_FILE).lower().endswith((".tif", ".tiff")):
        # ---- classified geology RASTER: majority (mode) resampling onto the predictor grid ----
        with rasterio.open(GEOLOGY_FILE) as gs:
            gsrc = gs.read(1).astype("int32")
            gnod = gs.nodata if gs.nodata is not None else -9999
            gdst = np.zeros((H, W), dtype="int32")
            reproject(gsrc, gdst, src_transform=gs.transform, src_crs=gs.crs, dst_transform=transform,
                      dst_crs=crs, src_nodata=gnod, dst_nodata=0, resampling=Resampling.mode)
        vat = Path(str(GEOLOGY_FILE) + ".vat.dbf")                                # ArcGIS attribute table
        lut = {}
        if vat.exists():
            t_ = gpd.read_file(vat)
            if GEOLOGY_FIELD in t_.columns:
                lut = dict(zip(t_["Value"].astype(int), t_[GEOLOGY_FIELD].astype(str).str.strip()))
            else:
                print(f"GEOLOGY_FIELD '{GEOLOGY_FIELD}' not in the raster attribute table {list(t_.columns)}. Codes used.")
        else:
            print("No .vat.dbf attribute table beside the raster. Unit codes are shown as numbers.")
        codes = sorted(int(v) for v in np.unique(gdst) if v > 0)
        units = [lut.get(c, str(c)) for c in codes]
        remap = np.zeros(max(codes) + 1, dtype=int); remap[codes] = np.arange(1, len(codes) + 1)
        geo_full = remap[gdst.ravel()[flat_idx]]
        del gdst, gsrc

    elif GEOLOGY_FILE:
        # ---- geology POLYGONS (shapefile, GeoPackage, GeoJSON): each cell takes the unit at its centre ----
        geo = gpd.read_file(GEOLOGY_FILE).to_crs(crs)
        if GEOLOGY_FIELD not in geo.columns:
            raise ValueError(f"GEOLOGY_FIELD '{GEOLOGY_FIELD}' not found. Columns are {list(geo.columns)}")
        units = sorted(geo[GEOLOGY_FIELD].dropna().astype(str).str.strip().unique())
        code = {u: i + 1 for i, u in enumerate(units)}
        shapes = [(g, code[str(u).strip()]) for g, u in zip(geo.geometry, geo[GEOLOGY_FIELD])
                  if g is not None and pd.notna(u)]
        ggrid = rasterize(shapes, out_shape=(H, W), transform=transform, fill=0, dtype="int32")
        geo_full = ggrid.ravel()[flat_idx]
        del ggrid

    if geo_full is not None:
        unit_names = np.array(["Unmapped"] + [_labels.get(u, u) for u in units], dtype=object)
        _nolab = [u for u in units if u not in _labels]
        print("GEO_SYMBOL codes without a display name:", _nolab if _nolab else "none")
        n_un = int((geo_full == 0).sum())
        print("Geological units on the grid (cells):",
              dict(zip(unit_names[1:], np.bincount(geo_full, minlength=len(unit_names))[1:].tolist())))
        if n_un:
            print(f"  {n_un} valid cells ({100 * n_un / N_CELLS:.1f}%) fall outside the geology and are 'Unmapped'.")

        gdf_ = pd.DataFrame({"u": geo_full, "hv": hv, "vh": vh, "p": pct_full[TARGET_MAP]})
        g = gdf_.groupby("u")
        idx_u = g.size().index.values
        occ_u = np.bincount(geo_full[pos_ids], minlength=len(unit_names))
        geo_tab = pd.DataFrame({
            "Geological unit": unit_names[idx_u],
            "Area (km2)": g.size().values * CELL_AREA_KM2,
            "Area share (%)": 100 * g.size().values / N_CELLS,
            "H+VH area (km2)": g.hv.sum().values * CELL_AREA_KM2,
            "Unit share of all H+VH (%)": 100 * g.hv.sum().values / max(hv.sum(), 1),
            "H+VH share of unit (%)": 100 * g.hv.mean().values,
            "Enrichment H+VH": g.hv.mean().values / hv.mean(),
            "Enrichment VH": g.vh.mean().values / vh.mean(),
            "Occurrences": occ_u[idx_u],
            "Occurrences per 100 km2": 100 * occ_u[idx_u] / (g.size().values * CELL_AREA_KM2),
            "Mean percentile": g.p.mean().values,
        }).sort_values("Enrichment H+VH", ascending=False)
        geo_tab.to_csv(OUT / "tables" / "T10_geology_vs_prospectivity.csv", index=False)
        sub = rng.choice(N_CELLS, size=min(100000, N_CELLS), replace=False)
        ct = pd.crosstab(cls_full[sub], geo_full[sub])
        chi2 = chi2_contingency(ct)[0]
        cramer_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        print(f"Cramér's V (prospectivity class vs geological unit, {len(sub):,} cells): {cramer_v:.3f}")
        display(geo_tab.round(2))
    else:
        print("GEOLOGY_FILE not set: geological-domain analysis skipped.")



def stage_4_7b_sampling_geological_unit():
    """Stage 4.7b. Sampling by geological unit

    What it does : counts occurrence, sampled-low and published-negative cells on every unit.
    Produces     : T10a_sampling_by_geological_unit.csv.
    """
    global low_u, neg_u, smp
    if geo_full is not None:
        low_u = np.bincount(geo_full[low_ids], minlength=len(unit_names)) if N_LOW else np.zeros(len(unit_names), int)
        neg_u = np.bincount(geo_full[neg_ids], minlength=len(unit_names)) if N_NEG else np.zeros(len(unit_names), int)
        smp = pd.DataFrame({"Geological unit": unit_names, "Occurrence cells": occ_u,
                            "Sampled-low cells": low_u, f"{NEG_LABEL} cells": neg_u}).iloc[1:]
        smp["Sampled cells"] = smp["Occurrence cells"] + smp["Sampled-low cells"]
        smp["Occurrence share of sampled cells (%)"] = (100 * smp["Occurrence cells"] / smp["Sampled cells"].replace(0, np.nan)).round(1)
        smp.to_csv(OUT / "tables" / "T10a_sampling_by_geological_unit.csv", index=False)
        display(smp)
    else:
        print("Skipped: geo_full is not None is false.")



def stage_4_7c_lineament_density_class():
    """Stage 4.7c. Lineament density by class

    What it does : compares lineament density across prospectivity classes and at the occurrences.
    Produces     : T11_LD_by_class.csv.
    """
    global ld_tab, ld, ld_pct, high_ld, rows_, c, m_, both, sub, kw, mw, d_, gb, ld_geo
    ld_tab = None
    if LD_NAME in names:
        ld = X_all[:, names.index(LD_NAME)]
        ld_pct = (rankdata(ld) / N_CELLS).astype("float32")
        high_ld = ld_pct >= HIGH_LD_PCT
        rows_ = []
        for c in range(5):
            m_ = cls_full == c
            rows_.append({"Class": labels[c], "Area (km2)": m_.sum() * CELL_AREA_KM2,
                          "Median LD": np.median(ld[m_]), "Mean LD percentile": ld_pct[m_].mean(),
                          "High-LD share of class (%)": 100 * high_ld[m_].mean()})
        ld_tab = pd.DataFrame(rows_)
        ld_tab.to_csv(OUT / "tables" / "T11_LD_by_class.csv", index=False)
        both = hv & high_ld
        sub = rng.choice(N_CELLS, size=min(50000, N_CELLS), replace=False)
        kw = kruskal(*[ld[sub][cls_full[sub] == c] for c in range(5) if (cls_full[sub] == c).sum() > 5])
        mw = mannwhitneyu(ld[pos_ids], ld[bg_eval], alternative="two-sided")
        print(f"High-LD cells: LD >= area percentile {HIGH_LD_PCT:.2f}")
        print(f"H+VH ground with high LD: {both.sum()*CELL_AREA_KM2:.1f} km2 "
              f"({100*both.sum()/max(hv.sum(),1):.1f}% of H+VH, expected {100*(1-HIGH_LD_PCT):.0f}% if unrelated)")
        print(f"Kruskal-Wallis LD across classes: H = {kw.statistic:.1f}, p = {kw.pvalue:.2e}")
        print(f"LD at occurrences vs area: median {np.median(ld[pos_ids]):.3g} vs {np.median(ld[bg_eval]):.3g}, "
              f"Mann-Whitney p = {mw.pvalue:.2e}")
        display(ld_tab.round(3))
        if geo_full is not None:
            d_ = pd.DataFrame({"u": geo_full, "both": both, "hv": hv})
            gb = d_.groupby("u")
            ld_geo = pd.DataFrame({"Geological unit": unit_names[gb.size().index.values],
                                   "H+VH and high-LD area (km2)": gb.both.sum().values * CELL_AREA_KM2,
                                   "H+VH area (km2)": gb.hv.sum().values * CELL_AREA_KM2})
            ld_geo["High-LD share of unit H+VH (%)"] = 100 * ld_geo["H+VH and high-LD area (km2)"] / ld_geo["H+VH area (km2)"].replace(0, np.nan)
            ld_geo["Share of all H+VH high-LD ground (%)"] = 100 * ld_geo["H+VH and high-LD area (km2)"] / max(both.sum() * CELL_AREA_KM2, 1e-9)
            ld_geo = ld_geo.sort_values("H+VH and high-LD area (km2)", ascending=False)
            ld_geo.to_csv(OUT / "tables" / "T12_highLD_prospective_by_geology.csv", index=False)
            display(ld_geo.round(2))
    else:
        print(f"LD_NAME '{LD_NAME}' is not among the predictors: lineament-density analysis skipped.")



def stage_4_7d_high_lineament_density_prospective_ground():
    """Stage 4.7d. High-lineament-density prospective ground by unit

    What it does : reports on which geological units the prospective, high-lineament-density ground lies.
    Produces     : T12_highLD_prospective_by_geology.csv.
    """
    global ld_df, occ_units, hosts
    if geo_full is not None and LD_NAME in names:
        ld_df = pd.DataFrame({"Unit": unit_names[geo_full], "LD": ld, "H+VH": hv})
        print("Median LD by geological unit (whole area)")
        display(ld_df.groupby("Unit")["LD"].median().round(1).sort_values())
        occ_units = pd.Series(unit_names[geo_full[pos_ids]]).value_counts()
        hosts = list(HOST_UNITS) if HOST_UNITS else list(occ_units.index[:2])
        print("Host units compared:", hosts)
        print("Median LD inside the host units, prospective (True) versus not (False)")
        display(ld_df[ld_df.Unit.isin(hosts)].groupby(["Unit", "H+VH"])["LD"].median().unstack().round(1))
        print(f"Median LD at occurrence cells versus {NEG_LABEL.lower()}, by host unit")
        display(pd.DataFrame({u: {"Occurrences": np.median(ld[pos_ids][unit_names[geo_full[pos_ids]] == u]),
                                  f"{NEG_LABEL}": np.median(ld[neg_ids][unit_names[geo_full[neg_ids]] == u])}
                              for u in hosts}).round(1))
    else:
        print("Skipped: geo_full is not None and LD_NAME in names is false.")



def stage_4_7e_lineament_density_occurrences_published_random():
    """Stage 4.7e. Lineament density, occurrences versus published random negatives

    What it does : Mann-Whitney test of lineament density between the two point sets, unit by unit.
    """
    global mannwhitneyu, u, a, b, r
    if geo_full is not None and LD_NAME in names and N_NEG:
        from scipy.stats import mannwhitneyu
        for u in hosts:
            a = ld[pos_ids][unit_names[geo_full[pos_ids]] == u]
            b = ld[neg_ids][unit_names[geo_full[neg_ids]] == u]
            r = mannwhitneyu(a, b, alternative="two-sided")
            print(f"{u:14s} occurrences n={len(a):3d}  published negatives n={len(b):3d}  "
                  f"median {np.median(a):.1f} vs {np.median(b):.1f}  Mann-Whitney p = {r.pvalue:.4f}")
    else:
        print("Skipped: geo_full is not None and LD_NAME in names and N_NEG is false.")



def stage_4_7f_layer_signature_class():
    """Stage 4.7f. Layer signature by class

    What it does : computes the median z-score of every layer in each class and tests the differences.
    Produces     : T13_predictor_signature_by_class.csv.
    """
    global sub, Zs, cs, sig
    sub = rng.choice(N_CELLS, size=min(30000, N_CELLS), replace=False)
    Zs = S(X_all[sub]); cs = cls_full[sub]

    sig = pd.DataFrame({labels[c]: np.median(Zs[cs == c], axis=0) for c in range(5) if (cs == c).any()}, index=names)
    sig["Kruskal-Wallis p"] = [kruskal(*[Zs[cs == c, j] for c in range(5) if (cs == c).sum() > 5]).pvalue for j in range(B)]
    sig.to_csv(OUT / "tables" / "T13_predictor_signature_by_class.csv")
    display(sig.round(3))



def stage_4_7g_occurrences_published_random_negatives():
    """Stage 4.7g. Occurrences versus published random negatives (preparation)

    What it does : collects the standardised layer values of both point sets.
    """
    global z_occ, z_low
    if N_NEG:
        z_occ, z_low = S(X_all[pos_ids]), S(X_all[neg_ids])
        display(pd.DataFrame({"Occurrences": np.median(z_occ, 0), NEG_LABEL: np.median(z_low, 0),
                              "Area": 0.0}, index=names).round(2))
    else:
        print("Skipped: N_NEG is false.")



def stage_4_7h_occurrences_published_random_negatives():
    """Stage 4.7h. Occurrences versus published random negatives (test)

    What it does : Mann-Whitney test on every layer.
    Produces     : T13a_occurrences_vs_non_occurrence_points.csv.
    """
    global mannwhitneyu, rows, j, n, r, sig_ol
    if N_NEG:
        from scipy.stats import mannwhitneyu
        rows = []
        for j, n in enumerate(names):
            r = mannwhitneyu(z_occ[:, j], z_low[:, j], alternative="two-sided")
            rows.append({"Predictor": n, "Median occurrences": np.median(z_occ[:, j]),
                         "Median published negatives": np.median(z_low[:, j]), "Mann-Whitney p": r.pvalue})
        sig_ol = pd.DataFrame(rows)
        sig_ol.to_csv(OUT / "tables" / "T13a_occurrences_vs_non_occurrence_points.csv", index=False)
        display(sig_ol.round(4))
    else:
        print("Skipped: N_NEG is false.")



def stage_5_1_extract_describe_rank_targets():
    """Stage 5.1. Extract, describe and rank the targets

    What it does : finds connected high-prospectivity patches, keeps those of at least TARGET_MIN_AREA_KM2, describes each one,
    assigns the tiers and saves the target outlines.
    Produces     : T (target table), tid_flat (target id of every cell), profile (mean z-score of each layer per target),
    T14_exploration_targets.csv, T15_target_predictor_profiles_z.csv and a GeoPackage in OUT/targets.
    """
    global sel, lab_grid, nlab, lab_flat, sizes, keep, remap, order, tid_flat, tid_grid, N_T, lin_dist, \
           lin, lgrid, in_t, tx, ty, d_occ, _, agree_lab, cell_df, gb, T, dom, occ_in, barren, \
           occ_units, host_ok, ll, zt, profile, polys, tg
    sel = np.zeros(H * W, dtype=bool); sel[flat_idx] = pct_full[TARGET_MAP] >= TARGET_MIN_PCT

    lab_grid, nlab = ndimage.label(sel.reshape(H, W), structure=np.ones((3, 3), dtype=int))
    lab_flat = lab_grid.ravel()[flat_idx]
    sizes = np.bincount(lab_flat, minlength=nlab + 1) * CELL_AREA_KM2
    keep = np.flatnonzero(sizes >= TARGET_MIN_AREA_KM2); keep = keep[keep > 0]

    remap = np.zeros(nlab + 1, dtype=int);
    order = keep[np.argsort(-sizes[keep])]
    remap[order] = np.arange(1, len(order) + 1)
    tid_flat = remap[lab_flat]                                  # 0 = not a target
    tid_grid = np.zeros(H * W, dtype="int32"); tid_grid[flat_idx] = tid_flat; tid_grid = tid_grid.reshape(H, W)


    N_T = len(order)
    print(f"{N_T} targets (>= {TARGET_MIN_AREA_KM2} km2) from {nlab} patches above percentile {TARGET_MIN_PCT}")
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_target_ids.tif", tid_flat.astype("float32"))

    lin_dist = None
    if LINEAMENT_FILE:
        lin = gpd.read_file(LINEAMENT_FILE).to_crs(crs)
        lgrid = rasterize([(g, 1) for g in lin.geometry if g is not None], out_shape=(H, W), transform=transform,
                          fill=0, dtype="uint8", all_touched=True)
        lin_dist = (ndimage.distance_transform_edt(lgrid == 0) * abs(transform.a) * M_PER_UNIT).ravel()[flat_idx]

    in_t = np.flatnonzero(tid_flat > 0)
    tx, ty = cell_xy(rows_all[in_t], cols_all[in_t])
    d_occ, _ = cKDTree(pos_xy).query(np.c_[tx, ty])
    agree_lab = np.sum([pct_full[n][in_t] >= TARGET_MIN_PCT for n in LABEL_MODELS], axis=0) / len(LABEL_MODELS)
    cell_df = pd.DataFrame({"tid": tid_flat[in_t], "pct": pct_full[TARGET_MAP][in_t], "agree_lab": agree_lab,
                            "agree": agree[in_t] / len(unc_models), "unc": unc[in_t], "novel": mess[in_t] < 0,
                            "x": tx, "y": ty, "d_occ_km": d_occ * M_PER_UNIT / 1000})
    if LD_NAME in names:
        cell_df["ld"] = ld[in_t]; cell_df["ld_pct"] = ld_pct[in_t]; cell_df["high_ld"] = high_ld[in_t]
    if geo_full is not None:
        cell_df["unit"] = unit_names[geo_full[in_t]]
    if lin_dist is not None:
        cell_df["lin_m"] = lin_dist[in_t]
    gb = cell_df.groupby("tid")
    T = pd.DataFrame({"Target": gb.size().index.values, "Area (km2)": gb.size().values * CELL_AREA_KM2,
                      "Centroid X": gb.x.mean().values, "Centroid Y": gb.y.mean().values,
                      "Mean percentile": gb.pct.mean().values, "Max percentile": gb.pct.max().values,
                      "Agreement fraction": gb.agree_lab.mean().values,
                      "All-method agreement": gb.agree.mean().values, "Cross-method SD": gb.unc.mean().values,
                      "Extrapolation share": gb.novel.mean().values})
    if LD_NAME in names:
        T["Mean LD"] = gb.ld.mean().values
        T["Mean LD percentile"] = gb.ld_pct.mean().values
        T["High-LD share"] = gb.high_ld.mean().values
        T["LD class"] = np.where(T["Mean LD percentile"] >= HIGH_LD_PCT, "High LD",
                        np.where(T["Mean LD percentile"] >= 0.5, "Moderate LD", "Low LD"))
    if geo_full is not None:
        dom = {t: s.value_counts(normalize=True) for t, s in gb.unit}
        T["Dominant unit"] = [dom[t].index[0] for t in T.Target]
        T["Dominant unit share"] = [dom[t].iloc[0] for t in T.Target]
        T["Second unit"] = [dom[t].index[1] if len(dom[t]) > 1 else "" for t in T.Target]
        T["Units crossed"] = [len(dom[t]) for t in T.Target]
    if lin_dist is not None:
        T["Mean distance to lineament (m)"] = gb.lin_m.mean().values
        T[f"Share within {LINEAMENT_BUFFER_M} m of lineament"] = gb.lin_m.apply(lambda v: np.mean(v <= LINEAMENT_BUFFER_M)).values
    occ_in = np.bincount(tid_flat[pos_ids], minlength=N_T + 1)
    T["Occurrences inside"] = occ_in[T.Target]
    if N_NEG:
        T[f"{NEG_LABEL} inside"] = np.bincount(tid_flat[neg_ids], minlength=N_T + 1)[T.Target]
    T["Sampled lows inside"] = np.bincount(tid_flat[low_ids], minlength=N_T + 1)[T.Target] if N_LOW else 0
    T["Nearest occurrence (km)"] = gb.d_occ_km.min().values
    T["Status"] = np.where(T["Occurrences inside"] > 0, "Known",
                  np.where(T["Nearest occurrence (km)"] <= NEAR_KNOWN_KM, "Near-known", "Greenfield"))
    barren = (T["Occurrences inside"] == 0) & (T["Sampled lows inside"] >= 3)
    T["Sampled barren"] = barren
    # Tier 1 also needs a dominant geological unit that hosts at least one known occurrence,
    # so that a target is not promoted on predictor values alone in a rock type with no known gold.
    if geo_full is not None and "Dominant unit" in T:
        occ_units = set(unit_names[geo_full[pos_ids]]) - {"Unmapped"}
        host_ok = T["Dominant unit"].isin(occ_units).values
    else:
        host_ok = np.ones(len(T), dtype=bool)
    T["Host unit has occurrences"] = host_ok
    T["Tier"] = np.where((T["Agreement fraction"] >= 0.6) & (T["Extrapolation share"] < 0.2) & ~barren & host_ok, "Tier 1",
                np.where((T["Agreement fraction"] >= 0.4) & (T["Extrapolation share"] < 0.5), "Tier 2", "Tier 3"))
    ll = gpd.GeoSeries(gpd.points_from_xy(T["Centroid X"], T["Centroid Y"]), crs=crs).to_crs("EPSG:4326")
    T["Longitude"] = ll.x.values; T["Latitude"] = ll.y.values

    T = T.sort_values(["Tier", "Agreement fraction", "Mean percentile"], ascending=[True, False, False])
    T["Rank"] = np.arange(1, len(T) + 1)

    zt = pd.DataFrame(S(X_all[in_t]), columns=names); zt["tid"] = tid_flat[in_t]

    profile = zt.groupby("tid").mean().loc[T.Target]
    profile.index = [f"T{t}" for t in T.Target]
    profile.to_csv(OUT / "tables" / "T15_target_predictor_profiles_z.csv")
    (OUT / "targets").mkdir(exist_ok=True)
    T.to_csv(OUT / "tables" / "T14_exploration_targets.csv", index=False)

    polys = [(shp_shape(gm), int(v)) for gm, v in rio_shapes(tid_grid, mask=tid_grid > 0, transform=transform)]
    tg = gpd.GeoDataFrame({"Target": [v for _, v in polys]}, geometry=[gm for gm, _ in polys], crs=crs).dissolve("Target").reset_index()
    tg = tg.merge(T, on="Target")
    tg.to_file(OUT / "targets" / f"{AREA_SLUG}_targets.gpkg", driver="GPKG")
    print(f"Targets by tier: {T.Tier.value_counts().to_dict()}  |  status: {T.Status.value_counts().to_dict()}")
    display(T.round(3).head(25))



def stage_5_2_show_key_target_columns():
    """Stage 5.2. Show the key target columns

    What it does : displays the columns most often needed (rank, tier, geology, lineament density, agreement, distance).
    """
    global cols
    cols = ["Rank", "Target", "Tier", "Status", "Area (km2)", "Dominant unit", "Dominant unit share",
            "Mean LD percentile", "Agreement fraction", "Extrapolation share", "Nearest occurrence (km)"]
    display(T[[c for c in cols if c in T.columns]].round(3))



def stage_6_1_block_size_sensitivity():
    """Stage 6.1. Block-size sensitivity

    What it does : repeats the spatial cross-validation of the lead models with blocks of half and twice BLOCK_SIZE_M.
    Produces     : bs_tab and T16_block_size_sensitivity.csv.
    """
    global bs_rows, fct, bm, r_, fl_, gp_, gn_, fn_, nb_, gl_, flo_, o_, n, ci, bs_tab
    bs_rows = []
    for fct in [1.0] + list(BLOCK_SENS_FACTORS):
        bm = BLOCK_SIZE_M * fct
        r_ = make_folds(bm)
        if r_ is None:
            print(f"Block {bm/1000:.1f} km: fewer than 3 occupied blocks, skipped"); continue
        fl_, gp_, gn_, fn_, nb_, gl_, flo_ = r_
        o_ = {n: oof[n] for n in LEAD_MODELS} if fct == 1.0 else cv_eval(LEAD_MODELS, fold_set=(fl_, gp_, fn_, flo_))[0]
        for n in LEAD_MODELS:
            ci = block_boot(o_[n], gp_, np.mean)
            bs_rows.append({"Block size (km)": bm / 1000, "Folds": len(fl_), "Model": n, "AUC": o_[n].mean(),
                            "CI low": ci[0], "CI high": ci[1], "Captured in top 10% area": np.mean(1 - o_[n] <= 0.10)})
        print(f"Block {bm/1000:.1f} km done")
    bs_tab = pd.DataFrame(bs_rows)
    bs_tab.to_csv(OUT / "tables" / "T16_block_size_sensitivity.csv", index=False)
    bs_tab.pivot(index="Model", columns="Block size (km)", values="AUC").round(3)



def stage_6_2_validation_against_both_negative_sets():
    """Stage 6.2. Validation against both negative sets

    What it does : ROC AUC, average precision and capture rates against the held-out published negatives and sampled lows, with paired
    comparisons against the random forest.
    Produces     : T17_validation_held_out_negatives.csv.
    """
    global VAL_SETS, far, rows_, boots, vname, o_neg, g_n, keep, n, pp, pn, y, sc, bt, d, t_, tp, fp, \
           ster_tab, bb, dd, i
    VAL_SETS = {}
    if N_LOW:
        VAL_SETS["Sampled lows (all)"] = (oof_low, g_low, np.ones(N_LOW, bool))
        far = d_low_occ >= NEG_BUFFER_M
        VAL_SETS[f"Sampled lows >= {NEG_BUFFER_M} m from occurrences"] = (oof_low, g_low, far)
        print(f"Sampled lows: {N_LOW} cells, {far.sum()} at least {NEG_BUFFER_M} m from an occurrence")
    if N_NEG:
        VAL_SETS[NEG_LABEL] = (oof_neg, g_neg, np.ones(N_NEG, bool))

    rows_, boots = [], {}
    for vname, (o_neg, g_n, keep) in VAL_SETS.items():
        for n in oof:
            pp, pn = oof[n], o_neg[n][keep]
            y = np.r_[np.ones(N_POS), np.zeros(len(pn))]; sc = np.r_[pp, pn]
            bt = roc_boot(pp, pn, g_pos, g_n[keep]); boots[(vname, n)] = bt
            d = {"Validation set": vname, "Way": way_of[n], "Model": n, "n negatives": len(pn),
                 "ROC AUC": roc_auc_score(y, sc),
                 "CI low": np.nanpercentile(bt, 2.5), "CI high": np.nanpercentile(bt, 97.5),
                 "Average precision": average_precision_score(y, sc)}
            for t_ in (0.10, 0.20, 0.30):
                tp = np.sum(1 - pp <= t_); fp = np.sum(1 - pn <= t_)
                d[f"Occ. captured top {int(t_*100)}%"] = tp / N_POS
                d[f"Negatives captured top {int(t_*100)}%"] = fp / len(pn)
                if vname.startswith("Sampled"):
                    d[f"Precision top {int(t_*100)}%"] = tp / max(tp + fp, 1)
            rows_.append(d)
    ster_tab = pd.DataFrame(rows_)
    for vname in VAL_SETS:
        bb = boots[(vname, BASELINE)]
        for n in oof:
            dd = boots[(vname, n)] - bb
            i = (ster_tab["Validation set"] == vname) & (ster_tab.Model == n)
            ster_tab.loc[i, f"AUC diff vs {BASELINE}"] = (ster_tab.loc[i, "ROC AUC"].values[0] -
                ster_tab.loc[(ster_tab["Validation set"] == vname) & (ster_tab.Model == BASELINE), "ROC AUC"].values[0])
            ster_tab.loc[i, "Diff CI low"] = np.nanpercentile(dd, 2.5)
            ster_tab.loc[i, "Diff CI high"] = np.nanpercentile(dd, 97.5)
            ster_tab.loc[i, "Diff bootstrap p"] = boot_p(dd) if n != BASELINE else np.nan
    ster_tab.to_csv(OUT / "tables" / "T17_validation_held_out_negatives.csv", index=False)
    display(ster_tab.round(3))



def stage_6_3_geology_only_baseline():
    """Stage 6.3. Geology-only baseline

    What it does : scores cells by the occurrence rate of their geological unit (learned in each training fold) and
    compares every model with it on the same held-out occurrences.
    Produces     : T26_geology_only_null.csv.
    """
    global roc_auc_score, u_pos, u_ev, u_neg, n_units, area_share, p_lith, n_lith, k, tr, te, occ_share, \
           rate, ref, te_neg, rows_b, n, p, pn, ci_, d, dd, tab_b
    if geo_full is None:
        print("Skipped: GEOLOGY_FILE is not set, so there is no geology-only baseline.")
    else:
        from sklearn.metrics import roc_auc_score
        u_pos, u_ev = geo_full[pos_ids], geo_full[bg_eval]
        u_neg = geo_full[neg_ids] if N_NEG else np.array([], int)
        n_units = int(geo_full.max()) + 1
        area_share = np.bincount(u_ev, minlength=n_units) / len(u_ev)
        p_lith = np.full(N_POS, np.nan); n_lith = np.full(N_NEG, np.nan)
        for k, (tr, te) in enumerate(folds):
            occ_share = (np.bincount(u_pos[tr], minlength=n_units) + 0.5) / (len(tr) + 0.5 * n_units)
            rate = occ_share / np.maximum(area_share, 1e-9)               # occurrence density ratio per unit
            ref = np.sort(rate[u_ev])
            p_lith[te] = percentile_vs(rate[u_pos[te]], ref)
            te_neg = np.flatnonzero(fold_neg == k) if N_NEG else np.array([], int)
            if len(te_neg):
                n_lith[te_neg] = percentile_vs(rate[u_neg[te_neg]], ref)
        rows_b = []
        for n, p, pn in [("Geology-only null", p_lith, n_lith)] + [(m, oof[m], oof_neg[m]) for m in ["Consensus", "OC-SVM", "GMM density", "Bagging-PU", "MaxEnt", "RF benchmark"]]:
            ci_ = block_boot(p, g_pos, np.mean)
            d = {"Model": n, "Presence-background AUC": p.mean(), "CI low": ci_[0], "CI high": ci_[1],
                 f"AUC vs {NEG_LABEL.lower()}": roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_NEG)], np.r_[p, pn]) if N_NEG else np.nan}
            if n != "Geology-only null":
                dd = block_boot(p - p_lith, g_pos, np.mean, return_dist=True)
                d.update({"Difference from null": np.mean(p - p_lith), "Diff CI low": np.nanpercentile(dd, 2.5),
                          "Diff CI high": np.nanpercentile(dd, 97.5), "Diff bootstrap p": boot_p(dd)})
            rows_b.append(d)
        tab_b = pd.DataFrame(rows_b)
        tab_b.to_csv(OUT / "tables" / "T26_geology_only_null.csv", index=False)
        print("\nB. Geology-only null model versus the prospectivity models (spatial CV, same folds)")
        display(tab_b.round(3))



def stage_6_4_within_unit_auc():
    """Stage 6.4. Within-unit AUC

    What it does : refits the label-using models in each fold and ranks every held-out occurrence against evaluation
    cells of its own unit only.
    Produces     : T27_within_unit_AUC.csv.
    """
    global WU_MODELS, wu, k, tr, te, t0, ctx, ev_pct_k, te_pct_k, n, cls, grid, prm, m, s_ev, s_te, j, \
           i, same, ref, c_ev, c_te, rows_c, p, ok, ci_, tab_c
    if geo_full is None:
        print("Skipped: GEOLOGY_FILE is not set, so the within-unit AUC cannot be computed.")
    else:
        WU_MODELS = ["OC-SVM", "GMM density", "Bagging-PU", "Elkan-Noto RF", "MaxEnt", "RF benchmark"]
        wu = {n: np.full(N_POS, np.nan) for n in WU_MODELS + ["Consensus"]}
        for k, (tr, te) in enumerate(folds):
            t0 = time.time()
            ctx = {"pos_xy": pos_xy[tr], "Xn": Xn[fold_neg != k] if N_NEG else None}
            ev_pct_k, te_pct_k = [], []
            for n in WU_MODELS:
                cls, grid = MODELS[n]
                prm = tune(cls, grid, Xp[tr], g_pos[tr], n)[0] if grid else {}
                m = cls(**prm).fit(Xp[tr], Xbg, ctx)
                s_ev, s_te = m.score(Xev), m.score(Xp[te])
                for j, i in enumerate(te):
                    same = s_ev[u_ev == u_pos[i]]
                    if len(same) >= 50:
                        wu[n][i] = percentile_vs(np.array([s_te[j]]), np.sort(same))[0]
                if n in LABEL_MODELS:
                    ref = np.sort(s_ev)
                    ev_pct_k.append(percentile_vs(s_ev, ref)); te_pct_k.append(percentile_vs(s_te, ref))
            c_ev, c_te = np.mean(ev_pct_k, axis=0), np.mean(te_pct_k, axis=0)
            for j, i in enumerate(te):
                same = c_ev[u_ev == u_pos[i]]
                if len(same) >= 50:
                    wu["Consensus"][i] = percentile_vs(np.array([c_te[j]]), np.sort(same))[0]
            print(f"C. fold {k+1}/{K} done in {time.time()-t0:.0f}s")
        rows_c = []
        for n, p in wu.items():
            ok = np.isfinite(p); ci_ = block_boot(p[ok], g_pos[ok], np.mean)
            rows_c.append({"Model": n, "Within-unit AUC": p[ok].mean(), "CI low": ci_[0], "CI high": ci_[1],
                           "Occurrences used": int(ok.sum()),
                           "Within-unit top 10% capture": np.mean(1 - p[ok] <= 0.10)})
        tab_c = pd.DataFrame(rows_c)
        tab_c.to_csv(OUT / "tables" / "T27_within_unit_AUC.csv", index=False)
        print("\nC. Within-unit AUC (0.5 = no better than random cells of the same geological unit)")
        display(tab_c.round(3))



def stage_6_5_sampling_footprint_baseline():
    """Stage 6.5. Sampling-footprint baseline

    What it does : scores cells by minus the distance to the nearest geochemical sample of the training folds and
    compares every model with that score on the same held-out occurrences, published negatives and
    sampled lows.
    Produces     : T26b_sampling_footprint_baseline.csv.
    """
    global all_xy, _b, _bid, g_all, ev_xy, p_fp, n_fp, l_fp, k, tr, te, keep_, tree_, sc, ref, te_neg, \
           te_low, rows_fp, n, p, pn, pl, ci_, d, dd, tab_fp
    all_xy = np.c_[geo_pts.geometry.x.values, geo_pts.geometry.y.values]        # every sample, raster CRS
    _b = BLOCK_SIZE_M / M_PER_UNIT
    _bid = lambda xy: (np.floor((xy[:, 0] - x0) / _b).astype(int) * 100000 + np.floor((xy[:, 1] - y0) / _b).astype(int))
    g_all = _bid(all_xy)
    ev_xy = np.c_[cell_xy(rows_all[bg_eval], cols_all[bg_eval])]
    p_fp = np.full(N_POS, np.nan); n_fp = np.full(N_NEG, np.nan); l_fp = np.full(N_LOW, np.nan)


    for k, (tr, te) in enumerate(folds):
        keep_ = ~np.isin(g_all, np.unique(g_pos[te]))              # drop every sample inside the held-out blocks
        tree_ = cKDTree(all_xy[keep_])
        sc = lambda xy: -tree_.query(xy)[0]                         # nearer the survey = higher score
        ref = np.sort(sc(ev_xy))
        p_fp[te] = percentile_vs(sc(pos_xy[te]), ref)
        te_neg = np.flatnonzero(fold_neg == k) if N_NEG else np.array([], int)
        if len(te_neg):
            n_fp[te_neg] = percentile_vs(sc(neg_xy[te_neg]), ref)
        te_low = np.flatnonzero(fold_low == k) if N_LOW else np.array([], int)
        if len(te_low):
            l_fp[te_low] = percentile_vs(sc(low_xy[te_low]), ref)
    rows_fp = []
    for n, p, pn, pl in [("Sampling-footprint baseline", p_fp, n_fp, l_fp)] + \
            [(m, oof[m], oof_neg[m], oof_low[m]) for m in ["Consensus", "Bagging-PU", "Elkan-Noto RF", "MaxEnt", "OC-SVM"] + BENCH]:
        ci_ = block_boot(p, g_pos, np.mean)
        d = {"Model": n, "Presence-background AUC": p.mean(), "CI low": ci_[0], "CI high": ci_[1],
             f"AUC vs {NEG_LABEL.lower()}": roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_NEG)], np.r_[p, pn]) if N_NEG else np.nan,
             "AUC vs sampled lows": roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_LOW)], np.r_[p, pl]) if N_LOW else np.nan}
        if n != "Sampling-footprint baseline":
            dd = block_boot(p - p_fp, g_pos, np.mean, return_dist=True)
            d.update({"Difference from baseline": np.mean(p - p_fp), "Diff CI low": np.nanpercentile(dd, 2.5),
                      "Diff CI high": np.nanpercentile(dd, 97.5), "Diff bootstrap p": boot_p(dd)})
        rows_fp.append(d)
    tab_fp = pd.DataFrame(rows_fp)
    tab_fp.to_csv(OUT / "tables" / "T26b_sampling_footprint_baseline.csv", index=False)
    print("Sampling-footprint baseline versus the prospectivity models (spatial CV, same folds)")
    display(tab_fp.round(3))



def stage_7_1_module_negative_selection_experiment():
    """Stage 7.1. Module A. Negative-selection experiment

    What it does : retrains DT, KNN and RF in every spatial fold with each negative strategy (random strategies
    repeated N_NEG_REPEATS times) and scores the held-out occurrences, published negatives and sampled lows.
    Produces     : strategies, make_learner, ns_raw, ns_tab, T21_negative_strategy_repeats.csv and
    T22_negative_strategy_summary.csv (drawn in Stage 8, Fig. 8).
    Time         : several minutes.
    """
    global LOW_TAG, strategies, fold_d, all_d, ns_rows, ns_oof, lname, sname, r, reps, t, rep, oo, on, \
           ol, k, tr, te, Xneg, pool_, m, ref, te_neg, te_low, d, n, lab_, ns_raw, mcols, ns_tab
    LOW_TAG = "low"   # marks the strategy that draws negatives from the SAMPLED low-gold sites
    strategies = ([(NEG_LABEL, None)] + ([("Sampled lows (< 50 ppb)", LOW_TAG)] if N_LOW else [])
                  + [(f"Buffer {r:g} m", r) for r in NEG_BUFFERS] + [("Random background", 0.0)])
    if N_NEG == 0:
        strategies = strategies[1:]; print(f"No {NEG_LABEL.lower()}: that strategy is skipped.")
    fold_d = [cKDTree(pos_xy[tr]).query(bg_train_xy)[0] * M_PER_UNIT for tr, _ in folds]
    all_d = cKDTree(pos_xy).query(bg_train_xy)[0] * M_PER_UNIT

    ns_rows, ns_oof = [], {}
    for lname in STRATEGY_LEARNERS:
        for sname, r in strategies:
            reps = 1 if r is None else N_NEG_REPEATS
            t = time.time()
            for rep in range(reps):
                oo = np.full(N_POS, np.nan); on = np.full(N_NEG, np.nan); ol = np.full(N_LOW, np.nan)
                for k, (tr, te) in enumerate(folds):
                    if r is None:
                        Xneg = Xn[fold_neg != k]
                    elif r == LOW_TAG:      # random subset of the training-fold sampled lows, one per occurrence
                        pool_ = np.flatnonzero(fold_low != k)
                        Xneg = Xl[np.random.default_rng(RANDOM_STATE + 1000 * rep + k).choice(pool_, size=min(len(tr), len(pool_)), replace=False)]
                    else:
                        Xneg = Xbg[draw_neg(fold_d[k], r, len(tr), RANDOM_STATE + 1000 * rep + k)]
                    m = make_learner(lname, RANDOM_STATE + rep).fit(np.r_[Xp[tr], Xneg], np.r_[np.ones(len(tr)), np.zeros(len(Xneg))])
                    ref = np.sort(m.predict_proba(Xev)[:, 1])
                    oo[te] = percentile_vs(m.predict_proba(Xp[te])[:, 1], ref)
                    te_neg = np.flatnonzero(fold_neg == k) if N_NEG else []
                    if len(te_neg):
                        on[te_neg] = percentile_vs(m.predict_proba(Xn[te_neg])[:, 1], ref)
                    te_low = np.flatnonzero(fold_low == k) if N_LOW else []
                    if len(te_low):
                        ol[te_low] = percentile_vs(m.predict_proba(Xl[te_low])[:, 1], ref)
                ns_oof[(lname, sname, rep)] = (oo, on)
                d = {"Learner": lname, "Strategy": sname, "Repeat": rep, "AUC (presence-bg)": oo.mean(),
                     "Captured in top 10% area": np.mean(1 - oo <= 0.10)}
                if N_NEG:
                    d[f"ROC AUC vs {NEG_LABEL.lower()}"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_NEG)], np.r_[oo, on])
                if N_LOW:   # held-out sampled lows: real sampled ground, never in the training folds
                    d["ROC AUC vs sampled lows"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_LOW)], np.r_[oo, ol])
                ns_rows.append(d)
            print(f"{lname:4s} {sname:20s} {reps} repeat(s) in {time.time()-t:.0f}s")
    for n, lab_ in [("Bagging-PU", "Unlabelled (Bagging-PU)"), ("Elkan-Noto RF", "Unlabelled (Elkan-Noto RF)"),
                    ("MaxEnt", "Background (MaxEnt)"), ("OC-SVM", "None (OC-SVM)")]:
        d = {"Learner": n, "Strategy": lab_, "Repeat": 0, "AUC (presence-bg)": oof[n].mean(),
             "Captured in top 10% area": np.mean(1 - oof[n] <= 0.10)}
        if N_NEG:
            d[f"ROC AUC vs {NEG_LABEL.lower()}"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_NEG)], np.r_[oof[n], oof_neg[n]])
        if N_LOW:
            d["ROC AUC vs sampled lows"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_LOW)], np.r_[oof[n], oof_low[n]])
        ns_rows.append(d)
    ns_raw = pd.DataFrame(ns_rows)
    ns_raw.to_csv(OUT / "tables" / "T21_negative_strategy_repeats.csv", index=False)
    mcols = [c for c in ["AUC (presence-bg)", f"ROC AUC vs {NEG_LABEL.lower()}", "ROC AUC vs sampled lows", "Captured in top 10% area"] if c in ns_raw]
    ns_tab = ns_raw.groupby(["Learner", "Strategy"], sort=False)[mcols].agg(["mean", "std", "min", "max"])
    ns_tab.columns = [f"{a} {b}" for a, b in ns_tab.columns]
    ns_tab = ns_tab.reset_index()
    ns_tab.to_csv(OUT / "tables" / "T22_negative_strategy_summary.csv", index=False)
    display(ns_tab.round(3))



def stage_7_2_module_b_map_stability_negative():
    """Stage 7.2. Module B. Map stability and negative contamination

    What it does : refits each learner on all occurrences with every negative strategy, measures how
    much of each negative set falls in prospective ground and how stable the maps are.
    Produces     : T23_negative_contamination.csv and T24_map_stability_by_strategy.csv. Raster file
    names keep only letters and numbers (Windows rejects "<").
    """
    global pu_ev, cons_full, fin_scores, contam_rows, lname, sname, r, reps, rep, neg_pos, Xneg, sel_, \
           m, s_, i, safe, contam, st_rows, ref_key, ss, tm, d, rs, stab
    pu_ev = pct_full["Bagging-PU"][bg_eval]; cons_full = pct_full["Consensus"]

    fin_scores, contam_rows = {}, []
    for lname in STRATEGY_LEARNERS:
        for sname, r in strategies:
            reps = 1 if r is None else N_NEG_REPEATS
            for rep in range(reps):
                if r is None:
                    neg_pos = neg_ids; Xneg = Xn
                elif r == LOW_TAG:
                    sel_ = np.random.default_rng(RANDOM_STATE + 7 * rep + 3).choice(N_LOW, size=min(N_POS, N_LOW), replace=False)
                    neg_pos = low_ids[sel_]; Xneg = Xl[sel_]
                else:
                    sel_ = draw_neg(all_d, r, N_POS, RANDOM_STATE + 7 * rep + 3)
                    neg_pos = bg_train[sel_]; Xneg = Xbg[sel_]
                m = make_learner(lname, RANDOM_STATE + rep).fit(np.r_[Xp, Xneg], np.r_[np.ones(N_POS), np.zeros(len(Xneg))])
                fin_scores[(lname, sname, rep)] = m.predict_proba(Xev)[:, 1]
                if lname == STRATEGY_LEARNERS[0]:
                    contam_rows.append({"Strategy": sname, "Repeat": rep,
                                        "Negatives in Bagging-PU top 10%": np.mean(pct_full["Bagging-PU"][neg_pos] >= 0.90),
                                        "Negatives in consensus top 10%": np.mean(cons_full[neg_pos] >= 0.90),
                                        "Negatives in Bagging-PU top 20%": np.mean(pct_full["Bagging-PU"][neg_pos] >= 0.80)})
                if WRITE_STRATEGY_MAPS and rep == 0 and lname == STRATEGY_LEARNERS[0]:
                    s_ = np.empty(N_CELLS, "float32")
                    for i in range(0, N_CELLS, CHUNK):
                        s_[i:i + CHUNK] = m.predict_proba(S(X_all[i:i + CHUNK]))[:, 1]
                    fin_scores[("map", sname)] = (rankdata(s_) / N_CELLS).astype("float32")
                    safe = re.sub(r"[^A-Za-z0-9]+", "_", sname).strip("_")
                    write_tif(OUT / "rasters" / f"{AREA_SLUG}_{lname}_neg_{safe}_percentile.tif", fin_scores[("map", sname)])
    contam = pd.DataFrame(contam_rows).groupby("Strategy", sort=False).mean(numeric_only=True).drop(columns="Repeat")
    contam.to_csv(OUT / "tables" / "T23_negative_contamination.csv")

    st_rows = []
    for lname in STRATEGY_LEARNERS:
        ref_key = (lname, NEG_LABEL, 0) if N_NEG else None
        for sname, r in strategies:
            reps = 1 if r is None else N_NEG_REPEATS
            ss = [fin_scores[(lname, sname, rep)] for rep in range(reps)]
            tm = [top_mask(v) for v in ss]
            d = {"Learner": lname, "Strategy": sname,
                 "Repeat stability (Jaccard top 10%)": np.mean([jacc(a, b) for a, b in combinations(tm, 2)]) if reps > 1 else np.nan,
                 "Spearman vs Bagging-PU": np.mean([spearmanr(v, pu_ev)[0] for v in ss]),
                 "Jaccard top 10% vs Bagging-PU": np.mean([jacc(t_, top_mask(pu_ev)) for t_ in tm])}
            if ref_key:
                rs = fin_scores[ref_key]
                d["Spearman vs published-design model"] = np.mean([spearmanr(v, rs)[0] for v in ss])
                d["Jaccard top 10% vs published-design model"] = np.mean([jacc(t_, top_mask(rs)) for t_ in tm])
            st_rows.append(d)
    stab = pd.DataFrame(st_rows)
    stab.to_csv(OUT / "tables" / "T24_map_stability_by_strategy.csv", index=False)
    display(stab.round(3)); display(contam.round(3))



def stage_8_1a_figure_settings():
    """Stage 8.1a. Figure settings

    What it does : applies the 600 dpi setting to every figure saved below, sets the Table 1 order of the layers
    and defines label_panels, which letters the panels (a), (b), ... in reading order.
    """
    global FIG_DPI, FIGS, TABLE1_ORDER
    FIG_DPI = 600
    plt.rcParams["savefig.dpi"] = FIG_DPI
    FIGS = OUT / "figures"

    # Order of the eight layers in Table 1 of the manuscript (magnetic, then radiometric)
    TABLE1_ORDER = ["RTE_Inv", "AS", "LD", "K", "eTh", "eU", "K_eTh", "eU_eTh"]



def stage_8_1b_fig6_prediction_rate_curves():
    """Stage 8.1b. Fig. 6 (F2). Prediction-rate curves

    What it does : for each learning family, the share of held-out occurrences captured against the share of the map
    selected, with the random forest for comparison, and the AUC of every model with its 95% interval.
    """
    global T_GRID, cap, styles, fig, axes, ways, ax, wname, members, i, n, ls, col, mk, best, pp, yy
    # ---------- F2. prediction-rate curves ----------
    T_GRID = np.linspace(0, 1, 201)
    cap = lambda p: np.array([np.mean(1 - p <= v) for v in T_GRID])
    styles = [("-", "#0072B2", None), ("--", "#D55E00", "o"), (":", "#009E73", "s"), ("-.", "#CC79A7", "^")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    ways = ["1. One-class", "2. PU learning", "3. Presence-background", "4. Unsupervised"]
    for ax, wname in zip(axes.flat[:4], ways):
        members = [n for n in MODELS if way_of[n] == wname]
        for i, n in enumerate(members):
            ls, col, mk = styles[i % 4]
            ax.plot(T_GRID, cap(oof[n]), ls=ls, color=col, marker=mk, markevery=20, ms=4, lw=1.4,
                    label=f"{n} (AUC {oof[n].mean():.3f})")
        ax.plot(T_GRID, cap(oof[BASELINE]), color="0.6", lw=2.2, alpha=0.8, label=f"{BASELINE} (AUC {oof[BASELINE].mean():.3f})")
        ax.plot([0, 1], [0, 1], color="0.7", ls=(0, (1, 2)), lw=1, label="Random")
        ax.set_title(f"Way {wname}"); ax.legend(loc="lower right")
    ax = axes.flat[4]
    best = perf[~perf.Model.isin(BENCH)].sort_values("AUC (presence-bg)", ascending=False).head(4).Model
    for i, n in enumerate(best):
        ls, col, mk = styles[i % 4]
        ax.plot(T_GRID, cap(oof[n]), ls=ls, color=col, marker=mk, markevery=20, ms=4, lw=1.4, label=n)
    ax.plot(T_GRID, cap(oof[BASELINE]), color="0.6", lw=2.2, alpha=0.8, label=BASELINE)
    ax.plot([0, 1], [0, 1], color="0.7", ls=(0, (1, 2)), lw=1)
    ax.set_title("Best four versus benchmark"); ax.legend(loc="lower right")

    for ax in axes.flat[:5]:
        ax.set_xlabel("Fraction of study area selected (ranked by prospectivity)")
        ax.set_ylabel("Fraction of held-out occurrences captured")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(color="0.9", lw=0.5)
    ax = axes.flat[5]
    pp = perf.sort_values("AUC (presence-bg)"); yy = np.arange(len(pp))

    ax.barh(yy, pp["AUC (presence-bg)"], color="0.75", edgecolor="black", lw=0.6)
    ax.errorbar(pp["AUC (presence-bg)"], yy, xerr=[pp["AUC (presence-bg)"] - pp["AUC 95% CI low"],
                pp["AUC 95% CI high"] - pp["AUC (presence-bg)"]], fmt="none", ecolor="black", capsize=2, lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels(pp.Model); ax.axvline(0.5, color="0.5", ls=":")


    ax.set_xlim(max(0.3, pp["AUC 95% CI low"].min() - 0.05), 1.0)
    ax.set_xlabel("Spatial-CV AUC (presence-background), 95% block-bootstrap CI"); ax.set_title("AUC summary")

    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F2_prediction_rate_curves.png", bbox_inches="tight"); plt.close("all")



def stage_8_1c_figs1_sensitivity_tuned_settings():
    """Stage 8.1c. Fig. S1 (F3). Sensitivity of the tuned settings

    What it does : AUC of the one-class SVM over every nu and kernel width (left) and of MaxEnt over beta (right).
    """
    global fig, axs, tb, im, i, j, v
    # ---------- F3. hyperparameter sensitivity ----------
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    if "OC-SVM" in tune_tabs:
        tb = tune_tabs["OC-SVM"].pivot(index="nu", columns="gamma_mult", values="inner CV AUC")
        im = axs[0].imshow(tb.values, cmap="Greys", aspect="auto", vmin=tb.values.min(), vmax=tb.values.max())
        axs[0].set_xticks(range(tb.shape[1])); axs[0].set_xticklabels(tb.columns)
        axs[0].set_yticks(range(tb.shape[0])); axs[0].set_yticklabels(tb.index)
        for i in range(tb.shape[0]):
            for j in range(tb.shape[1]):
                v = tb.values[i, j]
                axs[0].text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color="white" if v > tb.values.mean() else "black")
        axs[0].set_xlabel("γ multiplier (γ = multiplier / n features)"); axs[0].set_ylabel("ν")
        axs[0].set_title("OC-SVM spatial-CV AUC"); fig.colorbar(im, ax=axs[0], shrink=0.8)
    if "MaxEnt" in tune_tabs:
        tb = tune_tabs["MaxEnt"]
        axs[1].errorbar(tb["beta"], tb["inner CV AUC"], yerr=tb["sd"], color="black", marker="o", capsize=3)
        axs[1].set_xscale("log"); axs[1].set_xticks(tb["beta"]); axs[1].set_xticklabels([f"{b:g}" for b in tb["beta"]])
        axs[1].minorticks_off(); axs[1].set_xlabel("β regularisation multiplier")
        axs[1].set_ylabel("Spatial-CV AUC"); axs[1].set_title("MaxEnt sensitivity"); axs[1].grid(color="0.9")
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F3_hyperparameter_sensitivity.png"); plt.close("all")



def stage_8_1d_figs2_correlation_between_maps():
    """Stage 8.1d. Fig. S2 (F6). Correlation between maps

    What it does : draws the correlation matrix saved in T6, so the figure matches the table exactly.
    """
    global corr, labs, fig, ax, im, i, j, v
    # ---------- F6. map correlation (values read from T6, so they match the table exactly) ----------
    corr = pd.read_csv(OUT / "tables" / "T6_map_correlation_spearman.csv", index_col=0)
    labs = list(corr.columns)
    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(corr.values, cmap="Greys", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=45, ha="right")

    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs)

    for i in range(len(labs)):
        for j in range(len(labs)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.4 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F6_map_correlation.png"); plt.close("all")



def stage_8_1f_fig8_accuracy_under_each_negative():
    """Stage 8.1f. Fig. 8 (F17). Accuracy under each negative strategy

    What it does : mean, standard deviation (black bar) and full range over repeats (grey bar) of each metric of
    Module A, one panel per metric, with the negative-free models for comparison.
    """
    global fig, axs, order_s, ax, met, yy, lab_y, i, s_, d_, j, _, rw, y_, mk
    fig, axs = plt.subplots(1, len(mcols) - 1, figsize=(6.5 * (len(mcols) - 1), 4.6), squeeze=False, layout="constrained")
    order_s = [s for s, _ in strategies] + ["Unlabelled (Bagging-PU)", "Unlabelled (Elkan-Noto RF)", "Background (MaxEnt)", "None (OC-SVM)"]
    for ax, met in zip(axs[0], mcols[:-1]):
        yy, lab_y = [], []
        for i, s_ in enumerate(order_s):
            d_ = ns_tab[ns_tab.Strategy == s_]
            for j, (_, rw) in enumerate(d_.iterrows()):
                y_ = i + (j - (len(d_) - 1) / 2) * 0.3
                mk = {"RF": "o", "KNN": "s", "DT": "^"}.get(rw.Learner, "D")
                ax.errorbar(rw[f"{met} mean"], y_, xerr=0 if np.isnan(rw[f"{met} std"]) else rw[f"{met} std"],
                            fmt=mk, color="black", mfc={"KNN": "white", "RF": "black", "DT": "0.85"}.get(rw.Learner, "0.6"),
                            capsize=3, ms=5)
                ax.plot([rw[f"{met} min"], rw[f"{met} max"]], [y_, y_], color="0.6", lw=3, alpha=0.4, zorder=0)
        ax.set_yticks(range(len(order_s))); ax.set_yticklabels(order_s); ax.invert_yaxis()
        ax.set_xlabel(f"{met} (mean ± SD over repeats, grey bar = range)"); ax.grid(axis="x", color="0.9")
    axs[0][0].legend(handles=[Line2D([], [], marker="o", color="black", ls="", label="RF"),
                              Line2D([], [], marker="s", color="black", mfc="white", ls="", label="KNN"),
                              Line2D([], [], marker="^", color="black", mfc="0.85", ls="", label="DT"),
                              Line2D([], [], marker="D", color="black", mfc="0.6", ls="", label="Negative-free")], fontsize=8)
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F17_negative_strategy_accuracy.png", bbox_inches="tight"); plt.close("all")



def stage_8_1g_fig9_contamination_map_stability():
    """Stage 8.1g. Fig. 9 (F18). Contamination and map stability

    What it does : (a) share of each negative set in highly prospective ground, (b) stability and agreement of the
    top-10% zones of the first learner.
    """
    global fig, axs, c_, yy, s0, cols_, i, c
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    c_ = contam.reindex([s for s, _ in strategies])
    yy = np.arange(len(c_))
    axs[0].barh(yy - 0.2, c_["Negatives in Bagging-PU top 10%"] * 100, 0.4, color="0.3", edgecolor="black", lw=0.5, label="Bagging-PU top 10%")
    axs[0].barh(yy + 0.2, c_["Negatives in consensus top 10%"] * 100, 0.4, color="white", hatch="///", edgecolor="black", lw=0.5, label="Consensus top 10%")
    axs[0].axvline(10, color="0.5", ls=":", label="Expected for random cells")
    axs[0].set_yticks(yy); axs[0].set_yticklabels(c_.index); axs[0].invert_yaxis()


    axs[0].set_xlabel("Negatives falling in highly prospective ground (%)"); axs[0].legend(fontsize=8)

    axs[0].set_title("Negative contamination")
    s0 = stab[stab.Learner == STRATEGY_LEARNERS[0]].set_index("Strategy").reindex([s for s, _ in strategies])
    cols_ = [c for c in ["Repeat stability (Jaccard top 10%)", "Jaccard top 10% vs published-design model", "Jaccard top 10% vs Bagging-PU"] if c in s0]
    for i, c in enumerate(cols_):
        axs[1].barh(yy + (i - (len(cols_) - 1) / 2) * 0.27, s0[c], 0.27, color=["black", "0.6", "white"][i], hatch=["", "", "..."][i],
                    edgecolor="black", lw=0.5, label=c)
    axs[1].set_yticks(yy); axs[1].set_yticklabels(s0.index); axs[1].invert_yaxis(); axs[1].set_xlim(0, 1)



    axs[1].set_xlabel("Jaccard overlap of top-10% zones"); axs[1].legend(fontsize=7, loc="lower right")

    axs[1].set_title(f"Map stability ({STRATEGY_LEARNERS[0]})")
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F18_negative_contamination_stability.png", bbox_inches="tight"); plt.close("all")



def stage_8_2a_short_layer_codes():
    """Stage 8.2a. Short layer codes

    What it does : sets the short code of every layer (as in Table 1 of the manuscript) used in the figure labels.
    """
    global NEG_NAME, SHORT, short_names, FIGS
    NEG_NAME = NEG_LABEL
    SHORT = {"RTE_Inv": "RTE (inv.)", "K_eTh": "K/eTh", "eU_eTh": "eU/eTh"}
    short_names = [SHORT.get(n, n) for n in names]
    FIGS = OUT / "figures"



def stage_8_2b_fig7_roc_against_published_negatives():
    """Stage 8.2b. Fig. 7 (F14). ROC against the published negatives

    What it does : ROC curves of held-out occurrences against held-out published random negatives, one panel per family.
    """
    global o_neg, g_n, keep, yv, aucs, roc_styles, fig, axes, ax, wname, members, i, n, fpr, tpr, _, ls, \
           col
    # ---------- F14. ROC against held-out published random negatives ----------
    if N_NEG:
        o_neg, g_n, keep = oof_neg, g_neg, np.ones(N_NEG, bool)
        yv = np.r_[np.ones(N_POS), np.zeros(keep.sum())]
        aucs = {n: roc_auc_score(yv, np.r_[oof[n], o_neg[n][keep]]) for n in oof}
        roc_styles = [("-", "black", None), ("--", "0.35", None), (":", "black", None), ("-.", "0.35", None)]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), layout="constrained")
        for ax, wname in zip(axes, ways):
            members = [n for n in MODELS if way_of[n] == wname] + (["Consensus"] if wname == "3. Presence-background" else [])
            for i, n in enumerate(members):
                fpr, tpr, _ = roc_curve(yv, np.r_[oof[n], o_neg[n][keep]])
                ls, col, _ = roc_styles[i % 4]
                ax.plot(fpr, tpr, ls=ls, color=col, lw=1.5, label=f"{n} ({aucs[n]:.3f})")
            fpr, tpr, _ = roc_curve(yv, np.r_[oof[BASELINE], o_neg[BASELINE][keep]])
            ax.plot(fpr, tpr, color="0.65", lw=2.4, alpha=0.9, label=f"{BASELINE} ({aucs[BASELINE]:.3f})")
            ax.plot([0, 1], [0, 1], color="0.7", ls=":", lw=1)
            ax.set_title(f"Way {wname}")
            ax.set_xlabel(f"False positive rate ({NEG_LABEL.lower()})")
            ax.set_ylabel("True positive rate (held-out occurrences)")
            ax.legend(loc="lower right", fontsize=7); ax.set_aspect("equal")
        label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F14_validation_ROC.png"); plt.close("all")      # no overall title, so nothing overlaps



def stage_8_2c_figs3_block_size_sensitivity():
    """Stage 8.2c. Fig. S3 (F13). Block-size sensitivity

    What it does : AUC of the lead models with blocks of half, one and twice BLOCK_SIZE_M, each model with its own line and marker.
    """
    global bs_styles, fig, ax, i, n, d_, ls, mk
    # ---------- F13. block-size sensitivity, one unique style per model ----------
    bs_styles = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D"), ((0, (5, 1)), "v"), ((0, (1, 1)), "P"),
                 ((0, (3, 1, 1, 1)), "X"), ((0, (5, 5)), "*")]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, n in enumerate(LEAD_MODELS):
        d_ = bs_tab[bs_tab.Model == n].sort_values("Block size (km)")
        ls, mk = bs_styles[i % len(bs_styles)]
        ax.errorbar(d_["Block size (km)"], d_["AUC"], yerr=[d_["AUC"] - d_["CI low"], d_["CI high"] - d_["AUC"]],
                    ls=ls, color="black", marker=mk, mfc="white", ms=6, capsize=3, lw=1.1, label=n)
    ax.set_xscale("log"); ax.set_xticks(sorted(bs_tab["Block size (km)"].unique()))

    ax.set_xticklabels([f"{v:g}" for v in sorted(bs_tab["Block size (km)"].unique())]); ax.minorticks_off()

    ax.set_xlabel("Spatial block size (km)"); ax.set_ylabel("Spatial-CV AUC (presence-background)")

    ax.legend(fontsize=8); ax.grid(color="0.9")

    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F13_block_size_sensitivity.png"); plt.close("all")



def stage_8_2d_figs5_geological_enrichment():
    """Stage 8.2d. Fig. S5 (F9). Geological enrichment

    What it does : enrichment of each unit in the High and Very high classes, with the number of occurrences on it.
    """
    global gt, fig, ax, emax, yv_, e, o
    if geo_full is None:
        print("Skipped: GEOLOGY_FILE is not set, so there is no geological-enrichment figure.")
    else:
        gt = geo_tab[geo_tab["Area share (%)"] >= 0.5].sort_values("Enrichment H+VH")
        fig, ax = plt.subplots(figsize=(8, 0.36 * len(gt) + 1.6))
        ax.barh(gt["Geological unit"].astype(str), gt["Enrichment H+VH"], color="0.7", edgecolor="black", lw=0.5)
        ax.axvline(1, color="black", ls="--", lw=0.8)
        emax = float(gt["Enrichment H+VH"].max())
        ax.set_xlim(0, emax * 1.22)                      # room for the labels inside the frame
        for yv_, (e, o) in enumerate(zip(gt["Enrichment H+VH"], gt["Occurrences"])):
            ax.text(e + 0.02 * emax, yv_, f"(n = {int(o)})", va="center", fontsize=7)
        ax.set_xlabel("Enrichment in the high and very high classes\n(1 = proportional to the area share of the unit)")
        fig.tight_layout(); label_panels(fig)
        fig.savefig(dpi=FIG_DPI, fname=FIGS / "F9_geology_enrichment.png", bbox_inches="tight"); plt.close("all")



def stage_8_2e_fig13_permutation_importance():
    """Stage 8.2e. Fig. 13 (F7). Permutation importance

    What it does : one panel per model, layers sorted by the drop in AUC when shuffled.
    """
    global imp_s, nc, nr, fig, axes, ax, n, v
    # ---------- F7. permutation importance with short codes ----------
    imp_s = imp.rename(index=SHORT)
    nc = 4; nr = int(np.ceil(len(imp_s.columns) / nc))

    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 0.28 * B * nr + 1.6 * nr), squeeze=False)
    for ax, n in zip(axes.flat, imp_s.columns):
        v = imp_s[n].sort_values()
        ax.barh(v.index, v.values, color="0.7", edgecolor="black", lw=0.5)
        ax.axvline(0, color="black", lw=0.6); ax.set_title(n, fontsize=10); ax.tick_params(labelsize=8)
    for ax in axes.flat[len(imp_s.columns):]:
        ax.axis("off")
    fig.supxlabel("Mean drop in AUC when the predictor is permuted")
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F7_permutation_importance.png"); plt.close("all")



def stage_8_2f_fig15_layers_prospectivity_class():
    """Stage 8.2f. Fig. 15 (F10). Layers by prospectivity class

    What it does : box plots of the standardised value of every layer in each consensus class, panels in
    Table 1 order so that the letters match Fig. 3.
    """
    global sub10, Zs10, cs10, nc, nr, fig, axes, names_l, order10, k_, ax, j
    # ---------- F10. predictors by class with short codes ----------
    sub10 = np.random.default_rng(RANDOM_STATE).choice(N_CELLS, size=min(30000, N_CELLS), replace=False)
    Zs10 = S(X_all[sub10]); cs10 = cls_full[sub10]

    nc = 4; nr = int(np.ceil(B / nc))

    fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.6 * nr), squeeze=False, layout="constrained")
    names_l = list(names)
    order10 = [names_l.index(n) for n in TABLE1_ORDER if n in names_l] + \
              [j for j, n in enumerate(names_l) if n not in TABLE1_ORDER]       # Table 1 order, as in Fig. 3
    for k_, ax in enumerate(axes.flat):
        if k_ >= B:
            ax.axis("off"); continue
        j = order10[k_]
        ax.boxplot([Zs10[cs10 == c, j] for c in range(5)], showfliers=False, widths=0.6,
                   medianprops=dict(color="black"), patch_artist=True,
                   boxprops=dict(facecolor="0.85", edgecolor="black", lw=0.6))
        ax.set_xticks(range(1, 6)); ax.set_xticklabels(["VL", "L", "M", "H", "VH"], fontsize=8)
        ax.set_title(short_names[j], fontsize=9); ax.axhline(0, color="0.6", lw=0.5, ls=":")
    fig.supylabel("Standardised value (z)")
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F10_predictors_by_class.png"); plt.close("all")



def stage_8_2g_figs4_target_profiles():
    """Stage 8.2g. Fig. S4 (F12). Target profiles

    What it does : mean z-score of every layer within the twenty highest-ranked targets.
    """
    global top, fig, ax, im, i, j, v
    # ---------- F12. target profiles with short codes ----------
    top = profile.head(min(20, len(profile)))
    fig, ax = plt.subplots(figsize=(0.55 * B + 2.5, 0.32 * len(top) + 1.5))
    im = ax.imshow(top.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(B)); ax.set_xticklabels(short_names, rotation=45, ha="right")

    ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index)

    for i in range(top.shape[0]):
        for j in range(B):
            v = top.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 1.3 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Mean z-score in target")
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F12_target_profiles.png"); plt.close("all")




    print(f"Part 2 done: F7, F9, F10, F12, F13, F14 at {FIG_DPI} dpi")



def stage_8_3a_map_settings():
    """Stage 8.3a. Map settings

    What it does : loads the plotting and reprojection tools and sets the occurrence legend label.
    """
    global GEO, STEP_MIN, FIGS, N_OCC, OCC_LABEL
    GEO = "EPSG:4326"
    STEP_MIN = 5                      # graticule interval in minutes, as in Fig. 1
    FIGS = OUT / "figures"
    N_OCC = len(pos_xy)
    OCC_LABEL = f"Known gold occurrences (n = {N_OCC})"



def stage_8_3b_reprojection_map_axis_helpers():
    """Stage 8.3b. Reprojection and map-axis helpers

    What it does : to_ll reprojects any map to WGS 84, pts_ll converts points, geo_axes draws the degree ticks and the
    scale bar, occ draws the occurrences. The map frame is trimmed to avoid empty edges.
    """
    global _left, _right, _bottom, _top, dst_tr, dst_w, dst_h, ext_ll, _clon, _clat, frame, MID_LAT, \
           occ_lon, occ_lat, OCC_HANDLE, crs_note
    # ---------- reprojection of grids and points ----------
    _left, _right, _bottom, _top = ext[0], ext[1], ext[2], ext[3]
    dst_tr, dst_w, dst_h = calculate_default_transform(crs, GEO, W, H, left=_left, bottom=_bottom, right=_right, top=_top)
    ext_ll = [dst_tr.c, dst_tr.c + dst_tr.a * dst_w, dst_tr.f + dst_tr.e * dst_h, dst_tr.f]
    # The UTM rectangle is slightly rotated in longitude/latitude, so its bounding box has thin empty
    # wedges at the edges. The map frame is trimmed to the inner box that the data fill completely.
    _clon, _clat = warp_xy(crs, GEO, [_left, _right, _left, _right], [_bottom, _bottom, _top, _top])
    frame = [max(_clon[0], _clon[2]), min(_clon[1], _clon[3]), max(_clat[0], _clat[1]), min(_clat[2], _clat[3])]
    MID_LAT = 0.5 * (frame[2] + frame[3])

    occ_lon, occ_lat = pts_ll(pos_xy)

    OCC_HANDLE = Line2D([], [], ls="none", marker="o", mfc="white", mec="black", ms=5, label=OCC_LABEL)
    crs_note = "Geographic coordinates, WGS 84"



def stage_8_3c_fig3_eight_evidential_layers():
    """Stage 8.3c. Fig. 3 (F0). The eight evidential layers

    What it does : maps every input layer (original values, 2 to 98% colour stretch) in the order of Table 1 of the
    manuscript, each with its own colour bar, with the known occurrences on every panel.
    Produces     : F0_evidential_layers.png (panels (a) to (p)).
    """
    global LAYER_CMAP, names_l, order0, nc, nr, fig, axes, k_, ax, n, v, lo, hi, im, r_, c_, cb
    # ---------- F0. the eight evidential layers ----------
    LAYER_CMAP = "turbo"            # colour scale of the layer maps. Use "Greys" for monochrome
    names_l = list(names)
    order0 = [n for n in TABLE1_ORDER if n in names_l] + [n for n in names_l if n not in TABLE1_ORDER]
    nc = 4; nr = int(np.ceil(len(order0) / nc))

    fig, axes = plt.subplots(nr, nc, figsize=(3.75 * nc, 3.0 * nr), squeeze=False, layout="constrained")
    for k_, (ax, n) in enumerate(zip(axes.flat, order0)):
        v = X_all[:, names_l.index(n)].astype("float32")          # original (unscaled) values of the layer
        lo, hi = np.nanpercentile(v, [2, 98])                     # 2-98% stretch so outliers do not wash out the map
        im = ax.imshow(to_ll(v), extent=ext_ll, cmap=LAYER_CMAP, vmin=lo, vmax=hi, interpolation="nearest")
        occ(ax, s=4, lw=0.4)
        ax.set_title(SHORT.get(n, n), fontsize=9)
        geo_axes(ax, fs=5, scalebar=(k_ == 0))
        ax.xaxis.set_major_locator(mticker.MultipleLocator(10 / 60))   # 10' ticks, the panels are small
        ax.yaxis.set_major_locator(mticker.MultipleLocator(10 / 60))
        r_, c_ = divmod(k_, nc)
        ax.tick_params(labelbottom=(k_ + nc >= len(order0)), labelleft=(c_ == 0))   # outer labels only
        cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02, aspect=22, ticks=mticker.MaxNLocator(4))
        cb.ax.tick_params(labelsize=5.5)
    for ax in axes.flat[len(order0):]:
        ax.axis("off")
    fig.legend(handles=[OCC_HANDLE], loc="outside lower center", frameon=False, fontsize=9)
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F0_evidential_layers.png"); plt.close("all")



def stage_8_3d_fig4_spatial_folds():
    """Stage 8.3d. Fig. 4 (F1). Spatial folds

    What it does : occurrence cells marked by fold, with the sampled lows and the published random negatives, over a sample of the map.
    """
    global fig, ax, sub, _sx, _sy, s_lon, s_lat, markers, k, _, te, l_lon, l_lat, n_lon, n_lat
    # ---------- F1. spatial folds ----------
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    sub = np.random.default_rng(RANDOM_STATE).choice(N_CELLS, size=min(60000, N_CELLS), replace=False)
    _sx, _sy = cell_xy(rows_all[sub], cols_all[sub]); s_lon, s_lat = pts_ll(np.column_stack([_sx, _sy]))

    ax.scatter(s_lon, s_lat, s=0.2, c="0.85", rasterized=True)
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
    for k, (_, te) in enumerate(folds):
        ax.scatter(occ_lon[te], occ_lat[te], s=22, marker=markers[k % 10], facecolor="white", edgecolor="black",
                   linewidth=0.8, label=f"Known gold occurrences, fold {k+1} (n = {len(te)})", zorder=5)
    if N_LOW:
        l_lon, l_lat = pts_ll(low_xy)
        ax.scatter(l_lon, l_lat, s=2, c="0.55", marker=".", label=f"Sampled lows, < 50 ppb (n = {len(low_xy)})", zorder=4)
    if N_NEG:
        n_lon, n_lat = pts_ll(neg_xy)
        ax.scatter(n_lon, n_lat, s=10, c="black", marker="x", lw=0.6, label=f"{NEG_LABEL} (n = {len(neg_xy)})", zorder=5)
    geo_axes(ax); ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)

    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F1_spatial_folds.png", bbox_inches="tight"); plt.close("all")



def stage_8_3e_fig11_prospectivity_maps():
    """Stage 8.3e. Fig. 11 (F4). Prospectivity maps

    What it does : the area-percentile map of every model and the consensus.
    """
    global show, nc, nr, fig, axes, ax, n, im, cb
    # ---------- F4. prospectivity maps ----------
    show = list(MODELS) + ["Consensus"]
    nc = 3; nr = int(np.ceil(len(show) / nc))

    fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.9 * nr), squeeze=False, layout="constrained")
    for ax, n in zip(axes.flat, show):
        im = ax.imshow(to_ll(pct_full[n]), extent=ext_ll, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
        occ(ax, s=6); ax.set_title(n, fontsize=10)
        geo_axes(ax, fs=6, scalebar=(n == show[0]))
    for ax in axes.flat[len(show):]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6)
    cb.set_label("Prospectivity percentile (share of area ranked lower)")
    fig.legend(handles=[OCC_HANDLE], loc="outside lower center", frameon=False, fontsize=9)
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F4_prospectivity_maps.png", bbox_inches="tight"); plt.close("all")



def stage_8_3f_fig12_agreement_map():
    """Stage 8.3f. Fig. 12 (F5). Agreement map

    What it does : number of the seven negative-free models placing each cell in the top 10% of the map.
    """
    global fig, ax, nmod, cm, im, cb
    # ---------- F5. agreement map ----------
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    nmod = len(POS_ONLY); cm = plt.get_cmap("Greys", nmod + 1)

    im = ax.imshow(to_ll(agree), extent=ext_ll, cmap=cm, vmin=-0.5, vmax=nmod + 0.5, interpolation="nearest")
    occ(ax, s=9)
    cb = fig.colorbar(im, ax=ax, ticks=range(nmod + 1), shrink=0.85)
    cb.set_label(f"Number of methods ranking the cell in the top {int(round((1-AGREE_TOP)*100))}% of the area")
    geo_axes(ax); ax.legend(handles=[OCC_HANDLE], loc="upper right", fontsize=7, frameon=True)

    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F5_agreement_map.png"); plt.close("all")



def stage_8_3g_fig14_uncertainty_extrapolation():
    """Stage 8.3g. Fig. 14 (F8). Uncertainty and extrapolation

    What it does : (a) cross-method standard deviation and (b) MESS.
    """
    global fig, axs, im, ax
    # ---------- F8. uncertainty and MESS ----------
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.0), layout="constrained")
    im = axs[0].imshow(to_ll(unc), extent=ext_ll, cmap="Greys", interpolation="nearest")
    fig.colorbar(im, ax=axs[0], shrink=0.85, label="SD of area percentiles across methods")
    axs[0].set_title("(a) Cross-method uncertainty", fontsize=10)
    im = axs[1].imshow(to_ll(np.clip(mess, -50, 100)), extent=ext_ll, cmap="RdBu",
                       norm=TwoSlopeNorm(vmin=-50, vcenter=0, vmax=100), interpolation="nearest")
    fig.colorbar(im, ax=axs[1], shrink=0.85, label="MESS (negative = outside occurrence envelope)")
    axs[1].set_title("(b) Extrapolation risk (MESS)", fontsize=10)
    for ax in axs:
        occ(ax, s=7); geo_axes(ax)
        ax.legend(handles=[OCC_HANDLE], loc="upper right", fontsize=7, frameon=True)
    label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F8_uncertainty_MESS.png"); plt.close("all")



def stage_8_3h_fig16_targets():
    """Stage 8.3h. Fig. 16 (F11). Targets

    What it does : target outlines and labels over the geology (or the consensus map when no geology is set), Tier 1 targets in bold, occurrences as triangles.
    Labels that would overlap are nudged apart.
    """
    global fig, ax, gll, cm_, tll, xs, ys, c_lon, c_lat, placed, dx_min, dy_min, t, x_, y_, tier, _, \
           ha_, handles, present
    # ---------- F11. targets on geology ----------
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    if geo_full is not None:                                    # geology as the base map
        gll = to_ll(geo_full.astype("float32")); gll[gll == 0] = np.nan
        cm_ = plt.get_cmap(GEO_CMAP, len(unit_names) - 1)
        ax.imshow(gll, extent=ext_ll, cmap=cm_, vmin=0.5, vmax=len(unit_names) - 0.5, alpha=0.55, interpolation="nearest")
    else:                                                      # no geology: the consensus map in grey instead
        ax.imshow(to_ll(pct_full[TARGET_MAP]), extent=ext_ll, cmap="Greys", vmin=0, vmax=1, alpha=0.6, interpolation="nearest")
    tll = np.nan_to_num(to_ll((tid_flat > 0).astype("float32")), nan=0.0)
    xs = np.linspace(ext_ll[0], ext_ll[1], tll.shape[1]); ys = np.linspace(ext_ll[3], ext_ll[2], tll.shape[0])

    ax.contour(xs, ys[::-1], tll[::-1], levels=[0.5], colors="black", linewidths=0.9)
    c_lon, c_lat = warp_xy(crs, GEO, list(T["Centroid X"]), list(T["Centroid Y"]))
    placed = []
    dx_min = 0.028 * (frame[1] - frame[0]); dy_min = 0.022 * (frame[3] - frame[2])

    for t, x_, y_, tier in zip(T.Target, c_lon, c_lat, T.Tier):
        if tier != "Tier 3" or N_T <= 60:
            for _ in range(8):                                  # nudge labels that would overlap
                if any(abs(x_ - px) < dx_min and abs(y_ - py) < dy_min for px, py in placed):
                    y_ += dy_min
                else:
                    break
            placed.append((x_, y_))
            ha_ = "right" if x_ > frame[1] - 0.03 * (frame[1] - frame[0]) else ("left" if x_ < frame[0] + 0.03 * (frame[1] - frame[0]) else "center")
            ax.text(x_, y_, f"T{t}", fontsize=6.5 if N_T > 30 else 7, ha=ha_, va="center", clip_on=True,
                    fontweight="bold" if tier == "Tier 1" else "normal",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    occ(ax, s=10, marker="^")
    handles = [Line2D([], [], ls="none", marker="^", mfc="white", mec="black", ms=6, label=OCC_LABEL),
               Line2D([], [], color="black", lw=0.9, label="Exploration target outline"),
               Line2D([], [], ls="none", label="Bold label = Tier 1 target")]
    if geo_full is not None:
        present = np.unique(geo_full[geo_full > 0])
        handles += [Patch(facecolor=cm_(u - 1), alpha=0.55, label=unit_names[u]) for u in present]
    else:
        handles += [Patch(facecolor="0.5", alpha=0.6, label=f"{TARGET_MAP} area percentile (darker = higher)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)
    geo_axes(ax)
    fig.tight_layout(); label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F11_targets_on_geology.png", bbox_inches="tight"); plt.close("all")



def stage_8_3k_fig10_maps_negative_strategy():
    """Stage 8.3k. Fig. 10 (F19). Maps by negative strategy

    What it does : the first-repeat map of the first learner under every negative strategy, beside the negative-free
    Bagging-PU map, all as area percentiles in WGS 84 with the occurrences.
    """
    global keys, nc, nr, fig, axes, k_, ax, s_, v, im, spare
    if WRITE_STRATEGY_MAPS:
        keys = [s for s, _ in strategies] + ["Bagging-PU"]
        nc = 4; nr = int(np.ceil(len(keys) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.8 * nr), squeeze=False, layout="constrained")
        for k_, (ax, s_) in enumerate(zip(axes.flat, keys)):
            v = fin_scores[("map", s_)] if s_ != "Bagging-PU" else pct_full["Bagging-PU"]
            im = ax.imshow(to_ll(v), extent=ext_ll, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
            occ(ax, s=5)
            ax.set_title("Bagging-PU (no negatives)" if s_ == "Bagging-PU" else f"{STRATEGY_LEARNERS[0]}: {s_}", fontsize=9)
            geo_axes(ax, fs=6, scalebar=(k_ == 0))
        spare = list(axes.flat[len(keys):])
        for ax in spare:
            ax.axis("off")
        if spare:                                      # occurrence legend in the first empty panel
            spare[0].legend(handles=[OCC_HANDLE], loc="center", fontsize=9, frameon=True)
        else:
            fig.legend(handles=[OCC_HANDLE], loc="outside lower center", fontsize=9, frameon=True)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Area percentile")
        label_panels(fig); fig.savefig(dpi=FIG_DPI, fname=FIGS / "F19_maps_by_negative_strategy.png", bbox_inches="tight"); plt.close("all")
    else:
        print("Skipped: WRITE_STRATEGY_MAPS is False.")



def stage_8_3l_fig5_random_negatives_buffer_distance():
    """Stage 8.3l. Fig. 5 (F20). Random negatives by buffer distance

    What it does : maps the random negatives of the first repeat (the draw behind the Fig. 10 maps) for every
    buffer strategy and for random background, with the ground inside each buffer shaded.
    """
    global cx_all, cy_all, d_all, rand_strats, nc, nr, zone_cmap, fig, axes, k_, ax, s_, r_, idx, n_lon, \
           n_lat, zone, near, ttl, handles
    cx_all, cy_all = cell_xy(rows_all, cols_all)
    d_all = cKDTree(pos_xy).query(np.c_[cx_all, cy_all])[0] * M_PER_UNIT   # distance of every cell to the nearest occurrence (m)

    rand_strats = [(s, r) for s, r in strategies if r is not None and not isinstance(r, str)]
    nc = 2; nr = int(np.ceil(len(rand_strats) / nc))

    zone_cmap = ListedColormap(["0.94", "0.72"])

    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 4.6 * nr), squeeze=False, layout="constrained")
    for k_, (ax, (s_, r_)) in enumerate(zip(axes.flat, rand_strats)):
        idx = draw_neg(all_d, r_, N_POS, RANDOM_STATE + 3)          # same seed as repeat 0 of Module B
        n_lon, n_lat = pts_ll(bg_train_xy[idx])
        zone = (d_all <= r_).astype("float32") if r_ > 0 else np.zeros(N_CELLS, "float32")
        ax.imshow(to_ll(zone), extent=ext_ll, cmap=zone_cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.scatter(n_lon, n_lat, s=14, marker="x", c="black", lw=0.7, zorder=5)
        occ(ax, s=10)
        near = np.min(all_d[idx]) if len(idx) else np.nan
        ttl = "Random background, no buffer" if r_ == 0 else f"Random negatives beyond {r_:,.0f} m"
        ax.set_title(f"{ttl} (n = {len(idx)}, nearest {near:,.0f} m)", fontsize=9)
        geo_axes(ax, fs=6, scalebar=(k_ == 0))
    for ax in axes.flat[len(rand_strats):]:
        ax.axis("off")
    handles = [OCC_HANDLE,
               Line2D([], [], ls="none", marker="x", color="black", ms=5, label="Random negatives (first of the 20 draws)"),
               Patch(fc="0.72", ec="0.4", lw=0.5, label="Excluded zone (within the buffer of an occurrence)"),
               Patch(fc="0.94", ec="0.4", lw=0.5, label="Eligible ground")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    label_panels(fig)
    fig.savefig(dpi=FIG_DPI, fname=FIGS / "F20_random_negatives_by_buffer.png", bbox_inches="tight"); plt.close("all")



def stage_8_4_tiff_export():
    """Stage 8.4. TIFF export

    What it does : PNG to TIFF, manuscript numbering and a resolution report.
    Check        : the last line must report every figure as at least 400 dpi.
    """
    global FIGS, SUB, MIN_DPI, PAPER_NO, rows, png, im, dpi, rgb, tif, chk, low
    Image.MAX_IMAGE_PIXELS = None

    FIGS = OUT / "figures"
    SUB = OUT / "figures_tiff_submission"; SUB.mkdir(exist_ok=True)

    MIN_DPI = 400

    # figure file name -> figure number in the manuscript (Figs 1 and 2, location and workflow, are not made by this code)
    PAPER_NO = {"F0_evidential_layers": "3", "F1_spatial_folds": "4", "F20_random_negatives_by_buffer": "5",
                "F2_prediction_rate_curves": "6", "F14_validation_ROC": "7", "F17_negative_strategy_accuracy": "8",
                "F18_negative_contamination_stability": "9", "F19_maps_by_negative_strategy": "10",
                "F4_prospectivity_maps": "11", "F5_agreement_map": "12", "F7_permutation_importance": "13",
                "F8_uncertainty_MESS": "14", "F10_predictors_by_class": "15", "F11_targets_on_geology": "16",
                "F3_hyperparameter_sensitivity": "S1", "F6_map_correlation": "S2", "F13_block_size_sensitivity": "S3",
                "F12_target_profiles": "S4", "F9_geology_enrichment": "S5"}

    rows = []
    for png in sorted(FIGS.glob("*.png")):
        im = Image.open(png)
        dpi = round(float(im.info.get("dpi", (FIG_DPI, FIG_DPI))[0]))
        rgb = im.convert("RGB") if im.mode != "RGB" else im
        tif = png.with_suffix(".tif")
        rgb.save(tif, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
        if png.stem in PAPER_NO:
            rgb.save(SUB / f"Fig_{PAPER_NO[png.stem]}.tif", format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
        rows.append({"File": png.stem, "Paper figure": PAPER_NO.get(png.stem, "not used"),
                     "Width px": im.width, "Height px": im.height, "dpi": dpi,
                     "Print width at this dpi (cm)": round(im.width / dpi * 2.54, 1),
                     "OK (>= 400 dpi)": dpi >= MIN_DPI})
    chk = pd.DataFrame(rows)
    display(chk)
    low = chk[~chk["OK (>= 400 dpi)"]]
    if len(low):
        print(f"WARNING: {len(low)} figure(s) below {MIN_DPI} dpi. Rerun the figure stages:", list(low.File))
    else:
        print(f"All {len(chk)} figures are at least {MIN_DPI} dpi.")
    print("TIFFs beside the PNGs in:", FIGS.resolve())
    print("Manuscript-numbered TIFFs in:", SUB.resolve(), "(add Fig_1 and Fig_2 to this folder yourself)")



def stage_9_1_package_versions():
    """Stage 9.1. Package versions

    What it does : prints the Python and package versions used for this run.
    """
    print("Python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__,
          "| scikit-learn", sklearn.__version__, "| scipy", scipy.__version__, "| rasterio", _rio.__version__,
          "| geopandas", _gpd.__version__, "| matplotlib", _mpl.__version__,
          "| elapid", (elapid.__version__ if HAVE_ELAPID else "not installed"))



def stage_9_2_run_summary():
    """Stage 9.2. Run summary

    What it does : writes the main settings and counts of the run to run_summary.json in OUT_DIR.
    """
    global summary, fh
    summary = {
        "area": AREA_NAME, "predictors": names, "valid cells": int(N_CELLS),
        "cell area m2": round(CELL_AREA_KM2 * 1e6, 2), "occurrence cells": int(N_POS),
        f"{NEG_LABEL.lower()} (benchmark negatives, cells)": int(N_NEG),
        "sampled-low cells (independent validation)": int(N_LOW), "spatial folds": int(K),
        "block size m": BLOCK_SIZE_M, "background train": int(len(bg_train)), "background eval": int(len(bg_eval)),
        "maxent backend": ("elapid " + elapid.__version__) if HAVE_ELAPID else "IWLR fallback",
        "Elkan-Noto c": round(en.c, 4), "targets": int(N_T),
        "targets by tier": {k: int(v) for k, v in T.Tier.value_counts().items()} if N_T else {}, "runtime minutes": round((time.time() - T0) / 60, 1),
    }
    with open(OUT / "run_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    display(perf.sort_values("AUC (presence-bg)", ascending=False).round(3))



def stage_9_3_where_are_my_outputs():
    """Stage 9.3. Where are my outputs?

    What it does : lists every file written by the workflow.
    """
    global sub, files, f
    print("All outputs are in:", OUT.resolve())
    for sub in ["tables", "figures", "figures_tiff_submission", "rasters", "targets"]:
        files = sorted((OUT / sub).glob("*")) if (OUT / sub).exists() else []
        print(f"\n{sub} ({len(files)} files)")
        for f in files:
            print("  ", f.name)



# ==================================================================================================
# STAGE REGISTRY
# ==================================================================================================
STAGES = [
    ("0.2", stage_0_2_libraries_plot_style),
    ("1.1", stage_1_1_load_evidential_layers),
    ("1.2", stage_1_2_load_points),
    ("1.3", stage_1_3_background_scaling_spatial_blocks),
    ("2.1", stage_2_1_model_definitions),
    ("3.1", stage_3_1_spatial_cross_validation),
    ("3.2a", stage_3_2a_maxent_setting_sensitivity),
    ("3.2b", stage_3_2b_save_sensitivity_tables),
    ("3.3a", stage_3_3a_performance_table_paired_tests),
    ("3.3b", stage_3_3b_multiple_testing_correction),
    ("3.4a", stage_3_4a_where_do_sampled_lows_sit),
    ("3.4b", stage_3_4b_summary_sampled_lows),
    ("4.1", stage_4_1_final_models_map_export),
    ("4.2", stage_4_2_map_extent_correlation_between_maps),
    ("4.3", stage_4_3_fixed_area_classes),
    ("4.4", stage_4_4_permutation_importance),
    ("4.5", stage_4_5_label_frequency_implied_share_prospective),
    ("4.6a", stage_4_6a_uncertainty_mess),
    ("4.6b", stage_4_6b_extrapolation_prospectivity_class),
    ("4.7a", stage_4_7a_geology_prospective_ground),
    ("4.7b", stage_4_7b_sampling_geological_unit),
    ("4.7c", stage_4_7c_lineament_density_class),
    ("4.7d", stage_4_7d_high_lineament_density_prospective_ground),
    ("4.7e", stage_4_7e_lineament_density_occurrences_published_random),
    ("4.7f", stage_4_7f_layer_signature_class),
    ("4.7g", stage_4_7g_occurrences_published_random_negatives),
    ("4.7h", stage_4_7h_occurrences_published_random_negatives),
    ("5.1", stage_5_1_extract_describe_rank_targets),
    ("5.2", stage_5_2_show_key_target_columns),
    ("6.1", stage_6_1_block_size_sensitivity),
    ("6.2", stage_6_2_validation_against_both_negative_sets),
    ("6.3", stage_6_3_geology_only_baseline),
    ("6.4", stage_6_4_within_unit_auc),
    ("6.5", stage_6_5_sampling_footprint_baseline),
    ("7.1", stage_7_1_module_negative_selection_experiment),
    ("7.2", stage_7_2_module_b_map_stability_negative),
    ("8.1a", stage_8_1a_figure_settings),
    ("8.1b", stage_8_1b_fig6_prediction_rate_curves),
    ("8.1c", stage_8_1c_figs1_sensitivity_tuned_settings),
    ("8.1d", stage_8_1d_figs2_correlation_between_maps),
    ("8.1f", stage_8_1f_fig8_accuracy_under_each_negative),
    ("8.1g", stage_8_1g_fig9_contamination_map_stability),
    ("8.2a", stage_8_2a_short_layer_codes),
    ("8.2b", stage_8_2b_fig7_roc_against_published_negatives),
    ("8.2c", stage_8_2c_figs3_block_size_sensitivity),
    ("8.2d", stage_8_2d_figs5_geological_enrichment),
    ("8.2e", stage_8_2e_fig13_permutation_importance),
    ("8.2f", stage_8_2f_fig15_layers_prospectivity_class),
    ("8.2g", stage_8_2g_figs4_target_profiles),
    ("8.3a", stage_8_3a_map_settings),
    ("8.3b", stage_8_3b_reprojection_map_axis_helpers),
    ("8.3c", stage_8_3c_fig3_eight_evidential_layers),
    ("8.3d", stage_8_3d_fig4_spatial_folds),
    ("8.3e", stage_8_3e_fig11_prospectivity_maps),
    ("8.3f", stage_8_3f_fig12_agreement_map),
    ("8.3g", stage_8_3g_fig14_uncertainty_extrapolation),
    ("8.3h", stage_8_3h_fig16_targets),
    ("8.3k", stage_8_3k_fig10_maps_negative_strategy),
    ("8.3l", stage_8_3l_fig5_random_negatives_buffer_distance),
    ("8.4", stage_8_4_tiff_export),
    ("9.1", stage_9_1_package_versions),
    ("9.2", stage_9_2_run_summary),
    ("9.3", stage_9_3_where_are_my_outputs),
]



# ==================================================================================================
# RUNNERS
# ==================================================================================================
def stage_0_1_check_inputs():
    """Stage 0.1. Configuration check

    What it does : reports whether every input file named in the settings (or .env) exists.
    Check        : all 8 rasters, the point files and the geology file must be reported as found.
    """
    print("Settings changed in .env:", sorted(CONFIG) if CONFIG else "none")
    print("Geology file found:", Path(GEOLOGY_FILE).exists() if GEOLOGY_FILE else "not set (geology stages skipped)")
    if GEOLOGY_FILE and not Path(GEOLOGY_FILE).exists():
        print("  Shapefiles beside it:", sorted(p.name for p in Path(GEOLOGY_FILE).parent.glob("*.shp")))
    print("Known-occurrence file found:", Path(POSITIVE_FILE).exists() if POSITIVE_FILE else "not set (occurrences from GEOCHEM_FILE)")
    print("Sample file found: ", Path(GEOCHEM_FILE).exists())
    print("Published-label file found:", Path(STERILE_FILE).exists())
    _missing = [f for f in PREDICTORS.values() if not (Path(RASTER_DIR) / f).exists()]
    print("Predictor rasters found:", len(PREDICTORS) - len(_missing), "of", len(PREDICTORS),
          "| missing:", _missing if _missing else "none")


STAGES.insert(0, ("0.1", stage_0_1_check_inputs))
ANALYSIS = [f for sid, f in STAGES if not sid.startswith(("8", "9"))]
FIGURES  = [f for sid, f in STAGES if sid.startswith("8")]
RECORD   = [f for sid, f in STAGES if sid.startswith("9")]
_done = []


def run_stages(stages, verbose=True):
    """Runs stage functions in order, skipping any already run in this session."""
    import time as _time
    for f in stages:
        if f in _done:
            continue
        if verbose:
            print(f"\n{'=' * 100}\n{f.__doc__.strip().splitlines()[0]}\n{'=' * 100}", flush=True)
        t = _time.time()
        f()
        _done.append(f)
        if verbose:
            print(f"[{f.__name__} finished in {_time.time() - t:.1f} s]", flush=True)


def run_analysis(verbose=True):
    """Stages 0 to 7: data, models, spatial cross-validation, maps, targets, robustness checks and the
    negative-selection experiment. Writes every table and raster to OUT_DIR."""
    run_stages(ANALYSIS, verbose)


def make_figures(verbose=True):
    """Stage 8: every figure of the manuscript at FIG_DPI, plus the manuscript-numbered TIFFs."""
    run_stages(ANALYSIS, verbose)
    run_stages(FIGURES, verbose)


def write_record(verbose=True):
    """Stage 9: package versions, run_summary.json and the list of output files."""
    run_stages(ANALYSIS, verbose)
    run_stages(RECORD, verbose)

