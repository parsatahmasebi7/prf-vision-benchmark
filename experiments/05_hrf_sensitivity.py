"""
Is the persistent pRF-SIZE disagreement caused by my HRF assumption?

Experiment 04 ruled out data quantity: with 12 runs (matching the reference),
agreement with the published vistasoft solution is r ~ .995 for position but
plateaus at r ~ .76 for size. Lage-Castellanos et al. (2020, Front. Neurosci.
14:825, DOI 10.3389/fnins.2020.00825) predict this asymmetry from the geometry
of the Gaussian pRF model itself.

But there is a second confound I introduced: I hold the haemodynamic response
function fixed at a canonical double-gamma, while the reference pipeline may
assume or fit a different one. pRF size and HRF shape trade off against each
other -- a sluggish HRF can be partly absorbed by a larger sigma -- so an HRF
mismatch could manufacture size disagreement that has nothing to do with the
reliability of the size parameter.

This script refits the full 12-run data under a family of HRFs (varying the
response peak delay and the undershoot weight) and reports agreement with the
reference for each.

  - If r_size rises sharply for some HRF, the gap was largely an HRF-mismatch
    artifact of my setup and the structural claim must be weakened.
  - If r_size stays flat near .76 across plausible HRFs while r_position stays
    near .99, HRF choice does not explain the gap.

Usage:
    python experiments/05_hrf_sensitivity.py --dataset ds003787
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


def hrf_variant(tr=1.0, length=32.0, peak=6.0, under=16.0, ratio=0.35):
    """Double-gamma HRF with adjustable peak delay and undershoot weight.

    peak=6, under=16, ratio=0.35 reproduces the canonical SPM HRF used
    elsewhere in this repo.
    """
    from scipy.stats import gamma
    t = np.arange(0, length, tr)
    h = gamma.pdf(t, peak) - ratio * gamma.pdf(t, under)
    return h / h.sum()


def clean_run(ts):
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


def main(args):
    ds, sub, hemi = args.dataset, args.subject, args.hemi
    h = "lh" if hemi == "L" else "rh"

    roi = load_mgz(find_one(f"{ds}/derivatives/ROIs/{sub}/{h}.ROIs_V1-4.mgz"))
    v1 = np.where(np.round(roi) == 1)[0]
    runs_paths = sorted(glob.glob(
        f"{ds}/derivatives/fmriprep/{sub}/**/func/"
        f"*task-prf*_space-fsnative_hemi-{hemi}.func.mgz", recursive=True))
    print(f"V1 vertices: {len(v1)}   runs: {len(runs_paths)}")

    runs, oks = [], []
    for p in runs_paths:
        ts = load_mgz(p)
        if ts.ndim != 2:
            ts = ts.reshape(ts.shape[0], -1)
        c, ok = clean_run(ts[v1])
        runs.append(c)
        oks.append(ok)
    ok_all = np.all(oks, axis=0)
    data = np.mean(runs, axis=0)
    print(f"averaged data: {data.shape}")

    from scipy.io import loadmat
    stim = loadmat(find_one(
        f"{ds}/derivatives/stimulus_apertures/{sub}/**/*run-01_aperture.mat")
    )["stimulus"].astype(float)
    X, Y = prf.make_visual_field(max_ecc=MAX_ECC, n_pix=stim.shape[0])

    ref = {k: load_mgz(find_one(
        f"{ds}/derivatives/prfanalyze-vista/{sub}/**/{h}.{k}.mgz"))[v1]
        for k in ("x", "y", "sigma", "eccen", "vexpl")}

    params = pf.make_candidate_grid(MAX_ECC, n_pos=args.n_pos)

    # HRF family: vary peak delay, then undershoot weight
    variants = [("canonical", dict(peak=6.0, ratio=0.35))]
    for pk in (4.0, 5.0, 7.0, 8.0):
        variants.append((f"peak={pk:g}", dict(peak=pk, ratio=0.35)))
    for rt in (0.0, 0.15, 0.5):
        variants.append((f"undershoot={rt:g}", dict(peak=6.0, ratio=rt)))

    rows = []
    for name, kw in variants:
        hrf = hrf_variant(tr=TR, **kw)
        preds, good = pf.build_prediction_bank(stim, X, Y, hrf, params,
                                               verbose=False)
        est, ve = pf.grid_fit(data, preds, params, good, verbose=False)
        sel = np.where((ve >= args.ve_thresh) & ok_all)[0]
        if len(sel):
            idx = sel if len(sel) <= args.max_refine else \
                sel[np.argsort(-ve[sel])[:args.max_refine]]
            est, ve_r = pf.refine_vertices(data, est, stim, X, Y, hrf,
                                           MAX_ECC, idx=idx, verbose=False)
            ve[idx] = ve_r[idx]

        my_ecc = np.hypot(est[:, 0], est[:, 1])
        m = (ve >= args.ve_thresh) & ok_all & \
            (ref["vexpl"] >= args.ve_thresh) & \
            np.isfinite(ref["eccen"]) & np.isfinite(ref["sigma"]) & \
            (ref["eccen"] <= MAX_ECC)
        if m.sum() < 20:
            print(f"{name}: too few vertices, skipped")
            continue

        def r(a, b):
            return float(np.corrcoef(a, b)[0, 1])

        row = dict(hrf=name, n=int(m.sum()),
                   r_ecc=r(my_ecc[m], ref["eccen"][m]),
                   r_sigma=r(est[m, 2], ref["sigma"][m]),
                   median_VE=float(np.median(ve[m])),
                   median_sigma_mine=float(np.median(est[m, 2])),
                   median_sigma_ref=float(np.median(ref["sigma"][m])))
        row["gap"] = row["r_ecc"] - row["r_sigma"]
        rows.append(row)
        print(f"{name:16s} r_ecc={row['r_ecc']:.3f}  "
              f"r_sigma={row['r_sigma']:.3f}  gap={row['gap']:.3f}  "
              f"medVE={row['median_VE']:.3f}  "
              f"med_sigma {row['median_sigma_mine']:.2f} vs "
              f"{row['median_sigma_ref']:.2f}")

    print("\n=== HRF SENSITIVITY ===")
    print(f"{'HRF':16s} {'r_ecc':>7} {'r_sigma':>8} {'gap':>7} {'medVE':>7}")
    for row in rows:
        print(f"{row['hrf']:16s} {row['r_ecc']:7.3f} {row['r_sigma']:8.3f} "
              f"{row['gap']:7.3f} {row['median_VE']:7.3f}")

    best = max(rows, key=lambda x: x["r_sigma"])
    canon = [x for x in rows if x["hrf"] == "canonical"][0]
    print(f"\nbest r_sigma: {best['hrf']} = {best['r_sigma']:.3f} "
          f"(canonical = {canon['r_sigma']:.3f}, "
          f"improvement = {best['r_sigma'] - canon['r_sigma']:+.3f})")
    print("Interpretation: a large improvement means HRF mismatch was driving "
          "the size gap; a small one means it was not.")

    with open(os.path.join(OUT, f"hrf_sensitivity_{sub}_{hemi}.json"), "w") as f:
        json.dump(rows, f, indent=2)
    _plot(rows, sub, hemi)


def _plot(rows, sub, hemi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["hrf"] for r in rows]
    xs = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(xs, [r["r_ecc"] for r in rows], "o-", label="eccentricity")
    ax.plot(xs, [r["r_sigma"] for r in rows], "s-", label="pRF size (sigma)")
    ax.set_xticks(xs); ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("agreement with vistasoft (r)")
    ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend()
    ax.set_title(f"Does the HRF assumption explain the size gap? "
                 f"{sub} {hemi}H V1")
    fig.tight_layout()
    p = os.path.join(OUT, f"hrf_sensitivity_{sub}_{hemi}.png")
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
