"""
kibi_mpm.py
===========
Top-level workflow for the Kibi Area study

    "Sampled versus assumed negatives in gold prospectivity mapping from airborne magnetic and
     radiometric data in the Kibi Area, Ghana"

The core code (data loading, the ten models, spatial cross-validation, maps, targets, robustness
checks, the negative-selection experiment and the figures) is in `aux_func.py`. It is a clarity
refactor of the notebook that produced the manuscript: same logic, same settings, same seeds.

Typical use
-----------
    import kibi_mpm as mpm
    mpm.reproduce_all()                  # every table, raster and figure, then the check below
    mpm.check_against_published()        # compares the run with the numbers in the manuscript
    mpm.summary_statistics("outputs")    # per-layer summaries, no individual confidential values

or, from the command line,

    python kibi_mpm.py                   # everything
    python kibi_mpm.py --no-figures      # tables and rasters only
    python kibi_mpm.py --summary         # summary statistics only

A .env file must exist in the working directory (copy .env.example and edit the paths).

NOTE ON DATA: the airborne geophysical grids (Ghana Geological Survey Authority) and the soil
geochemical data (Kibi Gold Fields) are not distributed with this code. `make_synthetic()` writes
a synthetic dataset with the same file layout for demonstration and testing.
"""
from __future__ import annotations
import os
import sys

if not os.path.exists(".env"):
    raise FileNotFoundError("Missing .env file in the current directory. "
                            "Copy .env.example to .env and edit the paths and settings.")

import numpy as np
import pandas as pd
import aux_func as A
from synthetic import make_synthetic          # noqa: F401  (re-exported for convenience)

# ==================================================================================================
# Published numbers (manuscript run, Python 3.10, scikit-learn 1.5.2, elapid 1.0.3).
# check_against_published() compares a run with these and flags any deviation.
# ==================================================================================================
EXPECTED = {
    # data
    "Valid cells":                      (40782, 0),
    "Occurrence cells":                 (95, 0),
    "Published random negative cells":  (95, 0),
    "Sampled-low cells":                (568, 0),
    "Occupied 1 km blocks":             (20, 0),
    # presence-background AUC under spatial cross-validation (Table 3)
    "AUC OC-SVM":                       (0.929, 0.002),
    "AUC GMM density":                  (0.888, 0.002),
    "AUC Bagging-PU":                   (0.924, 0.002),
    "AUC Elkan-Noto RF":                (0.909, 0.002),
    "AUC MaxEnt":                       (0.912, 0.002),
    "AUC Isolation Forest":             (0.340, 0.002),
    "AUC Autoencoder":                  (0.435, 0.005),
    "AUC DT benchmark":                 (0.781, 0.002),
    "AUC KNN benchmark":                (0.894, 0.002),
    "AUC RF benchmark":                 (0.922, 0.002),
    "AUC Consensus":                    (0.935, 0.002),
    # baselines
    "AUC geology-only null":            (0.681, 0.002),
    "AUC sampling-footprint baseline":  (0.965, 0.002),
    "Within-unit AUC OC-SVM":           (0.908, 0.002),
    # maps and targets
    "Elkan-Noto label frequency c":     (0.296, 0.002),
    "Area outside envelope (MESS<0) %": (68.5, 0.2),
    "Cramer's V class vs unit":         (0.192, 0.002),
    "Targets":                          (26, 0),
    "Tier 1 targets":                   (7, 0),
    "Tier 2 targets":                   (18, 0),
    "Tier 3 targets":                   (1, 0),
}


def reproduce_all(figures=True, check=True, verbose=True):
    """Runs the complete workflow: stages 0 to 7 (tables and rasters), stage 8 (figures, optional)
    and stage 9 (package versions and run summary). Every output goes to OUT_DIR."""
    print("=" * 100)
    print("KIBI AREA: SAMPLED VERSUS ASSUMED NEGATIVES. REPRODUCIBILITY RUN")
    print("=" * 100)
    A.run_analysis(verbose)
    if figures:
        A.make_figures(verbose)
    A.write_record(verbose)
    if check:
        return check_against_published()


def _actual():
    """Collects the checked quantities from the finished run."""
    perf = A.perf.set_index("Model")["AUC (presence-bg)"]
    tab_b = A.tab_b.set_index("Model") if hasattr(A, "tab_b") else None
    tab_c = A.tab_c.set_index("Model") if hasattr(A, "tab_c") else None
    tiers = A.T.Tier.value_counts()
    act = {
        "Valid cells": A.N_CELLS, "Occurrence cells": A.N_POS, "Published random negative cells": A.N_NEG,
        "Sampled-low cells": A.N_LOW, "Occupied 1 km blocks": A.n_blocks,
        "AUC geology-only null": tab_b.loc["Geology-only null", "Presence-background AUC"] if tab_b is not None else np.nan,
        "AUC sampling-footprint baseline": A.tab_fp.set_index("Model").loc["Sampling-footprint baseline",
                                                                           "Presence-background AUC"],
        "Within-unit AUC OC-SVM": tab_c.loc["OC-SVM", "Within-unit AUC"] if tab_c is not None else np.nan,
        "Elkan-Noto label frequency c": A.final["Elkan-Noto RF"].c,
        "Area outside envelope (MESS<0) %": 100 * A.novel.mean(),
        "Cramer's V class vs unit": getattr(A, "cramer_v", np.nan),
        "Targets": A.N_T, "Tier 1 targets": int(tiers.get("Tier 1", 0)),
        "Tier 2 targets": int(tiers.get("Tier 2", 0)), "Tier 3 targets": int(tiers.get("Tier 3", 0)),
    }
    for m in perf.index:
        act[f"AUC {m}"] = perf[m]
    return act


def check_against_published():
    """Prints every checked quantity beside its published value and returns the comparison table."""
    act = _actual()
    rows = []
    for k, (exp, tol) in EXPECTED.items():
        got = float(act.get(k, np.nan))
        ok = np.isfinite(got) and abs(got - exp) <= tol + 1e-9
        rows.append({"Quantity": k, "This run": round(got, 3), "Published": exp, "Tolerance": tol,
                     "Status": "OK" if ok else "REVIEW"})
    tab = pd.DataFrame(rows)
    print("\n" + "-" * 100)
    print("CHECK AGAINST THE PUBLISHED NUMBERS")
    print(tab.to_string(index=False))
    print("-" * 100)
    print("ALL VALUES REPRODUCED." if (tab.Status == "OK").all() else
          "SOME VALUES DEVIATE (REVIEW rows). With the restricted Kibi data and the tested versions "
          "every row should read OK. Other library versions can move the last decimal.")
    tab.to_csv(A.OUT / "tables" / "check_against_published.csv", index=False)
    return tab


def summary_statistics(out_dir=None):
    """Per-layer summary statistics of the full grid and of the three point sets (occurrence cells,
    published random negatives and sampled lows). They describe the data without disclosing any
    individual confidential value. Runs stages 0.2 to 1.3 if they have not run yet."""
    A.run_stages([f for sid, f in A.STAGES if sid in ("0.2", "1.1", "1.2", "1.3")], verbose=False)

    def stats(X, label):
        return pd.DataFrame({"Set": label, "Layer": A.names, "n": len(X),
                             "min": X.min(0), "max": X.max(0), "mean": X.mean(0),
                             "std": X.std(0), "median": np.median(X, 0)})
    grid = stats(A.X_all, "All valid cells")
    pts = pd.concat([stats(A.X_all[A.pos_ids], "Occurrence cells"),
                     stats(A.X_all[A.neg_ids], A.NEG_LABEL + " (cells)"),
                     stats(A.X_all[A.low_ids], "Sampled-low cells")], ignore_index=True)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        grid.round(4).to_csv(os.path.join(out_dir, "summary_stats_grid.csv"), index=False)
        pts.round(4).to_csv(os.path.join(out_dir, "summary_stats_point_sets.csv"), index=False)
    return grid.round(4), pts.round(4)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Kibi Area sampled versus assumed negatives: reproducibility run")
    ap.add_argument("--no-figures", action="store_true", help="tables and rasters only (skips stage 8)")
    ap.add_argument("--summary", action="store_true", help="write the summary statistics only")
    a = ap.parse_args()
    if a.summary:
        g, p = summary_statistics(os.path.join(A.OUT_DIR, "tables"))
        print(g.to_string(index=False)); print(p.to_string(index=False))
        sys.exit(0)
    reproduce_all(figures=not a.no_figures)
