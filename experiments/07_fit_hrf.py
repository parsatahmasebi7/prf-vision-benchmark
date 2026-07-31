"""
Close the one documented gap between this pipeline and the reference: fit the
HRF instead of fixing it.

The reference parameterises the HRF by 5 values describing a difference of two
gamma functions, fits it per participant while holding pRF parameters fixed,
then refits the pRF parameters with the HRF held fixed (Himmelberg et al. 2021,
sec. 2.6 of the bioRxiv v4 preprint). Every experiment here up to 06 held a
canonical double-gamma fixed instead, which the README flags as the main
unmatched difference between the two pipelines.

This script mirrors the reference procedure:

  1. fit pRF parameters with the canonical HRF          (as in 03-06)
  2. hold those fixed and fit 5 HRF parameters on the best-fitting vertices
  3. hold the fitted HRF fixed and refit pRF parameters
  4. compare agreement with the reference, before and after

The cheap part is step 2: the neural response -- the stimulus-Gaussian overlap
before convolution -- does not depend on the HRF, so it is computed once per
vertex and every HRF evaluation is then a convolution plus a linear fit.

Reading the outcome:
  - if r_sigma rises substantially toward r_ecc, the size disagreement reported
    in 03-06 was largely an artifact of fixing the HRF, and the earlier claim
    must be weakened accordingly;
  - if it barely moves, the fixed HRF was not the explanation, and the one
    remaining pipeline difference has been ruled out.

Usage:
    python experiments/07_fit_hrf.py --dataset ds003787
"""
import os
import sys
import json
import glob
import argparse
import numpy as np
from scipy.optimize import minimize
from scipy.stats import gamma as gamma_dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import prf_model as prf          # noqa: E402
import prf_fast as pf            # noqa: E402

MAX_ECC = 12.4
TR = 1.0
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)

# 5 parameters: peak delay, peak dispersion, undershoot delay, undershoot
# dispersion, undershoot ratio. Canonical SPM values, used as the start point.
P0 = np.array([6.0, 1.0, 16.0, 1.0, 0.35])
BOUNDS = [(2.0, 12.0), (0.4, 3.0), (8.0, 24.0), (0.4, 3.0), (0.0, 0.8)]


def hrf5(p, tr=TR, length=32.0):
    """Difference of two gamma functions, 5 parameters, normalised to sum 1."""
    t = np.arange(0, length, tr)
    peak = gamma_dist.pdf(t, p[0], scale=p[1])
    under = gamma_dist.pdf(t, p[2], scale=p[3])
    h = peak - p[4] * under
    s = h.sum()
    return h / s if s != 0 else h


def load_mgz(path):
    import nibabel as nib
    return np.asarray(nib.load(path).get_fdata()).squeeze()


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(f"no file matches: {pattern}")
    return hits[0]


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


def neural_for(params, stim_flat, xy):
    """Stimulus-Gaussian overlap per vertex, before HRF convolution."""
    d2 = ((xy[None, :, 0] - params[:, 0:1]) ** 2 +
          (xy[None, :, 1] - params[:, 1:2]) ** 2)
    G = np.exp(-d2 / (2 * params[:, 2:3] ** 2))
    return G @ stim_flat                      # (n_vertices, T)


def sse_for_hrf(p, neural, data):
    """Residual sum of squares over vertices, with pRFs held fixed.

    Each vertex gets its own gain and baseline, solved in closed form, so the
    only free parameters here are the five HRF ones.
    """
    h = hrf5(p)
    T = neural.shape[1]
    pred = np.apply_along_axis(lambda v: np.convolve(v, h)[:T], 1, neural)
    mu = pred.mean(axis=1, keepdims=True)
    sd = pred.std(axis=1, keepdims=True)
    sd[sd == 0] = np.inf
    z = (pred - mu) / sd
    dz = data - data.mean(axis=1, keepdims=True)
    beta = (z * dz).sum(axis=1) / T           # z is unit variance
    resid = dz - beta[:, None] * z
    return float((resid ** 2).sum())


def fit_all(data, ok_all, stim, X, Y, hrf, params_grid, ve_thresh, max_refine):
    preds, good = pf.build_prediction_bank(stim, X, Y, hrf, params_grid,
                                           verbose=False)
    est, ve = pf.grid_fit(data, preds, params_grid, good, verbose=False)
    sel = np.where((ve >= ve_thresh) & ok_all)[0]
    if len(sel):
        idx = sel if len(sel) <= max_refine else \
            sel[np.argsort(-ve[sel])[:max_refine]]
        est, ve_r = pf.refine_vertices(data, est, stim, X, Y, hrf, MAX_ECC,
                                       idx=idx, verbose=False)
        ve[idx] = ve_r[idx]
    return est, ve


def agreement(est, ve, ref, ok_all, ve_thresh):
    my_ecc = np.hypot(est[:, 0], est[:, 1])
    m = (ve >= ve_thresh) & ok_all & (ref["vexpl"] >= ve_thresh) & \
        np.isfinite(ref["eccen"]) & np.isfinite(ref["sigma"]) & \
        (ref["eccen"] <= MAX_ECC)

    def r(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    return dict(
        n=int(m.sum()),
        r_ecc=r(my_ecc[m], ref["eccen"][m]),
        r_sigma=r(est[m, 2], ref["sigma"][m]),
        median_VE=float(np.median(ve[m])),
        median_sigma_mine=float(np.median(est[m, 2])),
        median_sigma_ref=float(np.median(ref["sigma"][m])),
    ), m


def main(args):
    ds, sub, hemi = args.dataset, args.subject, args.hemi
    h = "lh" if hemi == "L" else "rh"

    roi = load_mgz(find_one(f"{ds}/derivatives/ROIs/{sub}/{h}.ROIs_V1-4.mgz"))
    v1 = np.where(np.round(roi) == 1)[0]
    run_paths = sorted(glob.glob(
        f"{ds}/derivatives/fmriprep/{sub}/**/func/"
        f"*task-prf*_space-fsnative_hemi-{hemi}.func.mgz", recursive=True))
    print(f"V1 vertices: {len(v1)}   runs: {len(run_paths)}")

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

    from scipy.io import loadmat
    stim = loadmat(find_one(
        f"{ds}/derivatives/stimulus_apertures/{sub}/**/*run-01_aperture.mat")
    )["stimulus"].astype(float)
    n_pix = stim.shape[0]
    X, Y = prf.make_visual_field(max_ecc=MAX_ECC, n_pix=n_pix)
    stim_flat = stim.reshape(n_pix * n_pix, stim.shape[-1])
    xy = np.column_stack([X.ravel(), Y.ravel()])

    ref = {k: load_mgz(find_one(
        f"{ds}/derivatives/prfanalyze-vista/{sub}/**/{h}.{k}.mgz"))[v1]
        for k in ("sigma", "eccen", "vexpl")}

    params_grid = pf.make_candidate_grid(MAX_ECC, n_pos=args.n_pos)

    # ---- stage 1: fit pRF with the canonical HRF --------------------------
    print("\nstage 1: fitting pRF with the canonical HRF ...")
    hrf_canon = hrf5(P0)
    est0, ve0 = fit_all(data, ok_all, stim, X, Y, hrf_canon, params_grid,
                        args.ve_thresh, args.max_refine)
    before, m0 = agreement(est0, ve0, ref, ok_all, args.ve_thresh)
    print(f"  before: r_ecc={before['r_ecc']:.3f}  "
          f"r_sigma={before['r_sigma']:.3f}  n={before['n']}")

    # ---- stage 2: hold pRF fixed, fit 5 HRF parameters --------------------
    order = np.argsort(-ve0)
    keep = [i for i in order if ok_all[i]][:args.n_hrf_vertices]
    keep = np.array(keep)
    print(f"\nstage 2: fitting 5 HRF parameters on {len(keep)} vertices "
          f"(highest variance explained), pRF held fixed ...")
    neural = neural_for(est0[keep], stim_flat, xy)
    res = minimize(sse_for_hrf, P0, args=(neural, data[keep]),
                   method="L-BFGS-B", bounds=BOUNDS,
                   options=dict(maxiter=200))
    p_fit = res.x
    print(f"  canonical : peak={P0[0]:.2f} disp={P0[1]:.2f} "
          f"under={P0[2]:.2f} disp={P0[3]:.2f} ratio={P0[4]:.2f}")
    print(f"  fitted    : peak={p_fit[0]:.2f} disp={p_fit[1]:.2f} "
          f"under={p_fit[2]:.2f} disp={p_fit[3]:.2f} ratio={p_fit[4]:.2f}")
    print(f"  SSE {sse_for_hrf(P0, neural, data[keep]):.1f} -> "
          f"{res.fun:.1f}  ({'converged' if res.success else res.message})")

    # ---- stage 3: hold the fitted HRF fixed, refit pRF --------------------
    print("\nstage 3: refitting pRF with the fitted HRF ...")
    hrf_fit = hrf5(p_fit)
    est1, ve1 = fit_all(data, ok_all, stim, X, Y, hrf_fit, params_grid,
                        args.ve_thresh, args.max_refine)
    after, m1 = agreement(est1, ve1, ref, ok_all, args.ve_thresh)
    print(f"  after : r_ecc={after['r_ecc']:.3f}  "
          f"r_sigma={after['r_sigma']:.3f}  n={after['n']}")

    # ---- report -----------------------------------------------------------
    res_out = dict(
        subject=sub, hemi=hemi, n_runs=len(run_paths),
        hrf_canonical=[float(x) for x in P0],
        hrf_fitted=[float(x) for x in p_fit],
        hrf_fit_converged=bool(res.success),
        n_vertices_used_for_hrf=int(len(keep)),
        before=before, after=after,
        delta_r_sigma=round(after["r_sigma"] - before["r_sigma"], 4),
        delta_r_ecc=round(after["r_ecc"] - before["r_ecc"], 4),
        gap_before=round(before["r_ecc"] - before["r_sigma"], 4),
        gap_after=round(after["r_ecc"] - after["r_sigma"], 4),
    )
    print("\n=== FITTING THE HRF: BEFORE vs AFTER ===")
    print(f"{'':10} {'r_ecc':>8} {'r_sigma':>9} {'gap':>8} {'med sigma':>10}")
    for label, d in (("canonical", before), ("fitted", after)):
        print(f"{label:10} {d['r_ecc']:8.3f} {d['r_sigma']:9.3f} "
              f"{d['r_ecc'] - d['r_sigma']:8.3f} "
              f"{d['median_sigma_mine']:10.2f}")
    print(f"{'reference':10} {'':>8} {'':>9} {'':>8} "
          f"{after['median_sigma_ref']:10.2f}")
    print(f"\nchange in r_sigma: {res_out['delta_r_sigma']:+.4f}")
    print(f"change in gap    : {res_out['gap_after'] - res_out['gap_before']:+.4f}")

    p = os.path.join(OUT, f"hrf_fit_{sub}_{hemi}.json")
    with open(p, "w") as f:
        json.dump(res_out, f, indent=2)
    print(f"\nsaved -> {p}")
    _plot(hrf_canon, hrf_fit, before, after, est0, est1, ref, m1, sub, hemi)
    return res_out


def _plot(h_canon, h_fit, before, after, est0, est1, ref, m, sub, hemi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

    t = np.arange(len(h_canon)) * TR
    ax[0].plot(t, h_canon, label="canonical")
    ax[0].plot(t, h_fit, label="fitted")
    ax[0].axhline(0, color="k", lw=.6)
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("response (normalised)")
    ax[0].set_title("HRF: assumed vs fitted"); ax[0].legend()

    labels = ["eccentricity", "pRF size"]
    b = [before["r_ecc"], before["r_sigma"]]
    a = [after["r_ecc"], after["r_sigma"]]
    xs = np.arange(2)
    ax[1].bar(xs - .18, b, .36, label="canonical HRF")
    ax[1].bar(xs + .18, a, .36, label="fitted HRF")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(labels)
    ax[1].set_ylabel("agreement with vistasoft (r)")
    ax[1].set_ylim(0, 1); ax[1].legend(); ax[1].grid(alpha=.3, axis="y")
    ax[1].set_title("Does fitting the HRF close the gap?")

    ax[2].scatter(ref["sigma"][m], est0[m, 2], s=4, alpha=.25,
                  label="canonical HRF")
    ax[2].scatter(ref["sigma"][m], est1[m, 2], s=4, alpha=.25,
                  label="fitted HRF")
    lo = 0
    hi = max(np.percentile(ref["sigma"][m], 99),
             np.percentile(est1[m, 2], 99))
    ax[2].plot([lo, hi], [lo, hi], "r--", lw=1)
    ax[2].set_xlabel("vistasoft pRF size (deg)")
    ax[2].set_ylabel("my pRF size (deg)")
    ax[2].legend(fontsize=8); ax[2].set_title("pRF size, before and after")

    fig.suptitle(f"Fitting the HRF as the reference does - {sub} {hemi}H V1")
    fig.tight_layout()
    p = os.path.join(OUT, f"hrf_fit_{sub}_{hemi}.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    print(f"saved figure -> {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ds003787")
    ap.add_argument("--subject", default="sub-wlsubj001")
    ap.add_argument("--hemi", default="L", choices=["L", "R"])
    ap.add_argument("--n_pos", type=int, default=24)
    ap.add_argument("--ve_thresh", type=float, default=0.10)
    ap.add_argument("--max_refine", type=int, default=3000)
    ap.add_argument("--n_hrf_vertices", type=int, default=500,
                    help="vertices used to fit the HRF, highest VE first")
    main(ap.parse_args())
