"""
Fit the hand-rolled pRF model to real fMRI data (NYU Retinotopy, OpenNeuro
ds003787) and benchmark it against the published vistasoft solution shipped
with the dataset.

Verified acquisition facts (Himmelberg et al., 2021, NeuroImage 244:118609,
sec. 2.3 "PRF Stimulus"; DOI 10.1016/j.neuroimage.2021.118609):
  - stimulus windowed in a circular aperture of 12.4 deg RADIUS (24.8 deg dia.)
  - bar aperture 3.1 deg wide, 1/8 of the full extent
  - 24 steps per sweep, one step per second, synchronised to TR = 1 s
  - 8 sweep directions  ->  8 x 24 = 192 volumes per run
These match the shipped aperture files (100 x 100 x 192), checked at runtime.

Usage:
    python experiments/03_fit_real.py            # defaults to sub-wlsubj001, lh
    python experiments/03_fit_real.py --hemi R --subject sub-wlsubj001
"""
import os
import sys
import json
import glob
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import prf_model as prf          # noqa: E402
import prf_fast as pf            # noqa: E402

MAX_ECC = 12.4                   # deg, verified from the paper (see docstring)
TR = 1.0                         # s, verified
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)


# --------------------------------------------------------------------------- #
def load_mgz(path):
    import nibabel as nib
    return np.asarray(nib.load(path).get_fdata()).squeeze()


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(f"no file matches: {pattern}")
    return hits[0]


def percent_signal_change(ts):
    """ts: (n_vert, T) -> percent change from each vertex's own mean."""
    mu = ts.mean(axis=1, keepdims=True)
    mu[mu == 0] = np.nan
    return 100.0 * (ts - mu) / mu


def detrend_linear(ts):
    from scipy.signal import detrend
    return detrend(ts, axis=1, type="linear")


# --------------------------------------------------------------------------- #
def main(args):
    ds = args.dataset
    sub = args.subject
    hemi = args.hemi                      # "L" or "R"
    h = "lh" if hemi == "L" else "rh"

    # ---------------- ROI ---------------- #
    roi_path = find_one(f"{ds}/derivatives/ROIs/{sub}/{h}.ROIs_V1-4.mgz")
    roi = load_mgz(roi_path)
    print(f"ROI file      : {os.path.basename(roi_path)}  shape={roi.shape}")
    v1 = np.where(np.round(roi) == 1)[0]
    print(f"V1 vertices   : {len(v1)}")
    if len(v1) == 0:
        raise SystemExit("no V1 vertices found; check ROI label convention")

    # ---------------- BOLD runs ---------------- #
    run_paths = sorted(glob.glob(
        f"{ds}/derivatives/fmriprep/{sub}/**/func/"
        f"*task-prf*_space-fsnative_hemi-{hemi}.func.mgz", recursive=True))
    if not run_paths:
        raise SystemExit("no fsnative BOLD runs found - check download")
    print(f"BOLD runs     : {len(run_paths)}")

    runs = []
    for p in run_paths:
        ts = load_mgz(p)                       # (n_vert, T)
        if ts.ndim != 2:
            ts = ts.reshape(ts.shape[0], -1)
        print(f"  {os.path.basename(p)}  shape={ts.shape}")
        ts = ts[v1]
        ts = percent_signal_change(ts)
        ts = np.nan_to_num(ts)
        ts = detrend_linear(ts)
        runs.append(ts)

    T_each = {r.shape[1] for r in runs}
    if len(T_each) != 1:
        raise SystemExit(f"runs have different lengths: {T_each}")
    data = np.mean(runs, axis=0)               # apertures identical -> average
    print(f"averaged data : {data.shape}")

    # ---------------- stimulus ---------------- #
    from scipy.io import loadmat
    ap_paths = sorted(glob.glob(
        f"{ds}/derivatives/stimulus_apertures/{sub}/**/*run-01_aperture.mat",
        recursive=True))
    stim = loadmat(ap_paths[0])["stimulus"].astype(float)
    print(f"aperture      : {os.path.basename(ap_paths[0])}  shape={stim.shape}")

    # sanity: 8 sweeps x 24 steps = 192, and it must match the BOLD length
    if stim.shape[-1] != data.shape[1]:
        raise SystemExit(
            f"stimulus has {stim.shape[-1]} frames but BOLD has "
            f"{data.shape[1]} volumes - these must match")
    if stim.shape[-1] != 192:
        print(f"  NOTE: expected 192 frames from the paper, got {stim.shape[-1]}")

    n_pix = stim.shape[0]
    X, Y = prf.make_visual_field(max_ecc=MAX_ECC, n_pix=n_pix)
    hrf = prf.double_gamma_hrf(tr=TR)

    # ---------------- fit ---------------- #
    print("building prediction bank ...")
    params = pf.make_candidate_grid(MAX_ECC, n_pos=args.n_pos)
    print(f"  candidates: {params.shape[0]}")
    preds, good = pf.build_prediction_bank(stim, X, Y, hrf, params)

    print("grid fitting ...")
    est, ve = pf.grid_fit(data, preds, params, good)

    sel = np.where(ve >= args.ve_thresh)[0]
    print(f"vertices with grid VE >= {args.ve_thresh}: {len(sel)} / {len(ve)}")
    if args.refine and len(sel):
        idx = sel if len(sel) <= args.max_refine else \
            sel[np.argsort(-ve[sel])[:args.max_refine]]
        print(f"refining {len(idx)} vertices ...")
        est, ve_r = pf.refine_vertices(data, est, stim, X, Y, hrf, MAX_ECC,
                                       idx=idx)
        ve[idx] = ve_r[idx]

    my_x, my_y, my_s = est[:, 0], est[:, 1], est[:, 2]
    my_ecc = np.hypot(my_x, my_y)

    # ---------------- reference (vistasoft) ---------------- #
    base = f"{ds}/derivatives/prfanalyze-vista/{sub}/**/{h}."
    ref = {}
    for key in ("x", "y", "sigma", "eccen", "vexpl"):
        ref[key] = load_mgz(find_one(base + key + ".mgz"))[v1]
    print(f"vistasoft ref : loaded {list(ref)}")

    # comparison mask: both solutions must be decent
    m = (ve >= args.ve_thresh) & (ref["vexpl"] >= args.ve_thresh) & \
        np.isfinite(ref["eccen"]) & np.isfinite(ref["sigma"]) & \
        (ref["eccen"] <= MAX_ECC)
    print(f"comparison vertices: {m.sum()}")
    if m.sum() < 20:
        raise SystemExit("too few overlapping vertices to compare")

    def r(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    stats = {
        "subject": sub, "hemi": hemi, "n_runs": len(run_paths),
        "n_V1_vertices": int(len(v1)),
        "n_compared": int(m.sum()),
        "ve_threshold": args.ve_thresh,
        "r_eccentricity_vs_vista": r(my_ecc[m], ref["eccen"][m]),
        "r_sigma_vs_vista": r(my_s[m], ref["sigma"][m]),
        "r_x_vs_vista_x": r(my_x[m], ref["x"][m]),
        "r_y_vs_vista_y": r(my_y[m], ref["y"][m]),
        "median_VE_mine": float(np.median(ve[m])),
        "median_VE_vista": float(np.median(ref["vexpl"][m])),
    }
    # size-vs-eccentricity slope: the key biological sanity check
    for name, ecc, sig in (("mine", my_ecc[m], my_s[m]),
                           ("vista", ref["eccen"][m], ref["sigma"][m])):
        A = np.vstack([ecc, np.ones_like(ecc)]).T
        slope, intercept = np.linalg.lstsq(A, sig, rcond=None)[0]
        stats[f"size_vs_ecc_slope_{name}"] = float(slope)
        stats[f"size_vs_ecc_intercept_{name}"] = float(intercept)

    print("\n=== RESULTS ===")
    for k, v in stats.items():
        print(f"{k:32s} {v}")

    with open(os.path.join(OUT, f"real_fit_{sub}_{hemi}.json"), "w") as f:
        json.dump(stats, f, indent=2)

    _plot(my_ecc[m], my_s[m], ref["eccen"][m], ref["sigma"][m],
          my_x[m], ref["x"][m], my_y[m], ref["y"][m],
          ve[m], ref["vexpl"][m], sub, hemi, stats)
    return stats


# --------------------------------------------------------------------------- #
def _plot(my_ecc, my_s, v_ecc, v_s, my_x, v_x, my_y, v_y,
          my_ve, v_ve, sub, hemi, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))

    a = ax[0, 0]
    a.scatter(v_ecc, v_s, s=4, alpha=.25, label="vistasoft (reference)")
    a.scatter(my_ecc, my_s, s=4, alpha=.25, label="this implementation")
    for nm, c in (("vista", None), ("mine", None)):
        sl = stats[f"size_vs_ecc_slope_{nm}"]
        ic = stats[f"size_vs_ecc_intercept_{nm}"]
        xs = np.linspace(0, MAX_ECC, 10)
        a.plot(xs, sl * xs + ic, lw=2, label=f"{nm} fit (slope={sl:.2f})")
    a.set_xlabel("eccentricity (deg)"); a.set_ylabel("pRF size sigma (deg)")
    a.set_title("pRF size vs eccentricity (V1)"); a.legend(fontsize=7)

    for a, (p, q, nm, rk) in zip(
        [ax[0, 1], ax[0, 2], ax[1, 0], ax[1, 1]],
        [(v_ecc, my_ecc, "eccentricity (deg)", "r_eccentricity_vs_vista"),
         (v_s, my_s, "pRF size sigma (deg)", "r_sigma_vs_vista"),
         (v_x, my_x, "x (deg)", "r_x_vs_vista_x"),
         (v_y, my_y, "y (deg)", "r_y_vs_vista_y")]):
        a.scatter(p, q, s=4, alpha=.25)
        lo, hi = min(p.min(), q.min()), max(p.max(), q.max())
        a.plot([lo, hi], [lo, hi], "r--", lw=1)
        a.set_xlabel(f"vistasoft {nm}"); a.set_ylabel(f"mine {nm}")
        a.set_title(f"r = {stats[rk]:.3f}")

    a = ax[1, 2]
    a.hist(v_ve, bins=40, alpha=.55, label="vistasoft")
    a.hist(my_ve, bins=40, alpha=.55, label="mine")
    a.set_xlabel("variance explained"); a.set_ylabel("vertices")
    a.set_title("VE distribution"); a.legend(fontsize=8)

    fig.suptitle(f"pRF benchmark vs vistasoft - {sub} {hemi}H, V1 "
                 f"(n={stats['n_compared']} vertices)", y=1.0)
    fig.tight_layout()
    p = os.path.join(OUT, f"real_fit_{sub}_{hemi}.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    print(f"\nsaved figure -> {p}")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ds003787")
    ap.add_argument("--subject", default="sub-wlsubj001")
    ap.add_argument("--hemi", default="L", choices=["L", "R"])
    ap.add_argument("--n_pos", type=int, default=24,
                    help="candidate positions per axis")
    ap.add_argument("--ve_thresh", type=float, default=0.10)
    ap.add_argument("--refine", action="store_true", default=True)
    ap.add_argument("--no-refine", dest="refine", action="store_false")
    ap.add_argument("--max_refine", type=int, default=4000)
    main(ap.parse_args())
