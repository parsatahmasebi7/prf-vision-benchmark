"""
Is the weak agreement on pRF SIZE a property of the model, or just an artifact
of how much data I fed it?

Experiment 03 found near-perfect agreement with the published vistasoft
solution on pRF POSITION (r ~ .99) but much weaker agreement on pRF SIZE
(r ~ .72). Lage-Castellanos et al. (2020, Front. Neurosci. 14:825,
DOI 10.3389/fnins.2020.00825) predict exactly this asymmetry: goodness-of-fit
is far less sensitive to size than to position, so size is intrinsically less
reliable.

But there is a competing explanation I introduced myself: experiment 03 used
only a subset of the available runs, while the reference solution used the full
session. Less data -> noisier size estimates. That confound has to be ruled out
before the asymmetry can be attributed to the model.

This script refits using 1, 2, 4, ... N runs and tracks how agreement with the
reference changes:
  - if r_size climbs steeply toward r_position as runs are added, the gap was
    mostly a data-quantity artifact of my setup;
  - if r_size plateaus well below r_position while r_position stays flat and
    high, the asymmetry is structural, as predicted.

Usage:
    python experiments/04_runcount_experiment.py --dataset ds003787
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

MAX_ECC = 12.4
TR = 1.0
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def load_mgz(path):
    import nibabel as nib
    return np.asarray(nib.load(path).get_fdata()).squeeze()


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(f"no file matches: {pattern}")
    return hits[0]


def clean_run(ts):
    """percent signal change + linear detrend, with bad vertices flagged.

    Returns (cleaned, ok_mask). A vertex is bad if its mean is zero/non-finite
    (medial wall, dropout) or if cleaning produced non-finite values. These are
    excluded rather than silently zero-filled, so they cannot contaminate the
    correlations.
    """
    from scipy.signal import detrend
    mu = ts.mean(axis=1)
    ok = np.isfinite(mu) & (np.abs(mu) > 1e-6) & np.isfinite(ts).all(axis=1)
    out = np.zeros_like(ts)
    if ok.any():
        psc = 100.0 * (ts[ok] - mu[ok, None]) / mu[ok, None]
        psc = detrend(psc, axis=1, type="linear")
        good2 = np.isfinite(psc).all(axis=1)
        idx = np.where(ok)[0]
        out[idx[good2]] = psc[good2]
        ok[idx[~good2]] = False
    return out, ok


def fit_subset(run_paths, v1, stim, X, Y, hrf, preds, params, good,
               ve_thresh, max_refine):
    runs, oks = [], []
    for p in run_paths:
        ts = load_mgz(p)
        if ts.ndim != 2:
            ts = ts.reshape(ts.shape[0], -1)
        c, ok = clean_run(ts[v1])
        runs.append(c)
        oks.append(ok)
    ok_all = np.all(oks, axis=0)
    data = np.mean(runs, axis=0)

    est, ve = pf.grid_fit(data, preds, params, good, verbose=False)
    sel = np.where((ve >= ve_thresh) & ok_all)[0]
    if len(sel):
        idx = sel if len(sel) <= max_refine else \
            sel[np.argsort(-ve[sel])[:max_refine]]
        est, ve_r = pf.refine_vertices(data, est, stim, X, Y, hrf, MAX_ECC,
                                       idx=idx, verbose=False)
        ve[idx] = ve_r[idx]
    return est, ve, ok_all


def main(args):
    ds, sub, hemi = args.dataset, args.subject, args.hemi
    h = "lh" if hemi == "L" else "rh"

    roi = load_mgz(find_one(f"{ds}/derivatives/ROIs/{sub}/{h}.ROIs_V1-4.mgz"))
    v1 = np.where(np.round(roi) == 1)[0]
    print(f"V1 vertices: {len(v1)}")

    all_runs = sorted(glob.glob(
        f"{ds}/derivatives/fmriprep/{sub}/**/func/"
        f"*task-prf*_space-fsnative_hemi-{hemi}.func.mgz", recursive=True))
    print(f"runs available: {len(all_runs)}")
    if len(all_runs) < 2:
        raise SystemExit("need at least 2 runs for this experiment")

    from scipy.io import loadmat
    stim = loadmat(find_one(
        f"{ds}/derivatives/stimulus_apertures/{sub}/**/*run-01_aperture.mat")
    )["stimulus"].astype(float)
    X, Y = prf.make_visual_field(max_ecc=MAX_ECC, n_pix=stim.shape[0])
    hrf = prf.double_gamma_hrf(tr=TR)

    print("building prediction bank (once, reused for every subset) ...")
    params = pf.make_candidate_grid(MAX_ECC, n_pos=args.n_pos)
    preds, good = pf.build_prediction_bank(stim, X, Y, hrf, params,
                                           verbose=False)
    print(f"  candidates: {params.shape[0]}")

    ref = {k: load_mgz(find_one(
        f"{ds}/derivatives/prfanalyze-vista/{sub}/**/{h}.{k}.mgz"))[v1]
        for k in ("x", "y", "sigma", "eccen", "vexpl")}

    counts = [c for c in (1, 2, 4, 8, 12) if c <= len(all_runs)]
    if len(all_runs) not in counts:
        counts.append(len(all_runs))
    rows = []
    for n in counts:
        print(f"\n--- fitting with {n} run(s) ---")
        est, ve, ok_all = fit_subset(
            all_runs[:n], v1, stim, X, Y, hrf, preds, params, good,
            args.ve_thresh, args.max_refine)
        my_ecc = np.hypot(est[:, 0], est[:, 1])
        m = (ve >= args.ve_thresh) & ok_all & \
            (ref["vexpl"] >= args.ve_thresh) & \
            np.isfinite(ref["eccen"]) & np.isfinite(ref["sigma"]) & \
            (ref["eccen"] <= MAX_ECC)
        if m.sum() < 20:
            print("  too few vertices, skipping")
            continue

        def r(a, b):
            return float(np.corrcoef(a, b)[0, 1])

        row = dict(
            n_runs=n, n_vertices=int(m.sum()),
            r_x=r(est[m, 0], ref["x"][m]),
            r_y=r(est[m, 1], ref["y"][m]),
            r_ecc=r(my_ecc[m], ref["eccen"][m]),
            r_sigma=r(est[m, 2], ref["sigma"][m]),
            median_VE=float(np.median(ve[m])),
        )
        # store the derived gap too, so every number reported in the README
        # exists in a machine-readable file rather than only in the printout
        row["gap"] = round(row["r_ecc"] - row["r_sigma"], 6)
        rows.append(row)
        print(f"  n={m.sum():5d}  r_ecc={row['r_ecc']:.3f}  "
              f"r_sigma={row['r_sigma']:.3f}  medVE={row['median_VE']:.3f}")

    print("\n=== RUN-COUNT EXPERIMENT ===")
    print(f"{'runs':>5} {'vertices':>9} {'r_ecc':>7} {'r_sigma':>8} "
          f"{'gap':>7} {'medVE':>7}")
    for row in rows:
        gap = row["r_ecc"] - row["r_sigma"]
        print(f"{row['n_runs']:5d} {row['n_vertices']:9d} "
              f"{row['r_ecc']:7.3f} {row['r_sigma']:8.3f} "
              f"{gap:7.3f} {row['median_VE']:7.3f}")

    with open(os.path.join(OUT, f"runcount_{sub}_{hemi}.json"), "w") as f:
        json.dump(rows, f, indent=2)
    _plot(rows, sub, hemi)


def _plot(rows, sub, hemi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = [r["n_runs"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(n, [r["r_ecc"] for r in rows], "o-", label="eccentricity")
    ax[0].plot(n, [r["r_sigma"] for r in rows], "s-", label="pRF size (sigma)")
    ax[0].set_xlabel("number of runs averaged")
    ax[0].set_ylabel("agreement with vistasoft (r)")
    ax[0].set_ylim(0, 1); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[0].set_title("Does more data close the size gap?")
    ax[1].plot(n, [r["r_ecc"] - r["r_sigma"] for r in rows], "d-", color="crimson")
    ax[1].set_xlabel("number of runs averaged")
    ax[1].set_ylabel("r(position) - r(size)")
    ax[1].grid(alpha=.3); ax[1].set_title("Position-minus-size gap")
    fig.suptitle(f"pRF size reliability vs data quantity - {sub} {hemi}H V1")
    fig.tight_layout()
    p = os.path.join(OUT, f"runcount_{sub}_{hemi}.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    print(f"\nsaved figure -> {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ds003787")
    ap.add_argument("--subject", default="sub-wlsubj001")
    ap.add_argument("--hemi", default="L", choices=["L", "R"])
    ap.add_argument("--n_pos", type=int, default=24)
    ap.add_argument("--ve_thresh", type=float, default=0.10)
    ap.add_argument("--max_refine", type=int, default=3000)
    main(ap.parse_args())
