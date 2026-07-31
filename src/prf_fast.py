"""
Fast pRF fitting for real data via a precomputed prediction bank.

The naive fitter in `prf_model.py` recomputes the stimulus-Gaussian overlap for
every candidate pRF *and* every voxel. With a 100x100x192 stimulus and thousands
of vertices that is hopeless. The standard trick (used by vistasoft / prfpy /
analyzePRF) is:

  1. Build ONE bank of candidate predictions:  preds[n_cand, T]
     - reshape stimulus to (n_pix*n_pix, T)
     - stack candidate Gaussians as (n_cand, n_pix*n_pix)
     - a single matrix multiply gives all neural timecourses at once (BLAS)
     - convolve with HRF, then z-score
  2. Fit every vertex by correlating its z-scored timecourse against the bank.
     For a z-scored predictor with a free gain and intercept, the variance
     explained of the best linear fit is exactly r^2, so argmax(r) is the
     grid-search winner and r^2 is its VE. No per-voxel regression needed.
  3. Optionally refine the winner per vertex with bounded nonlinear least
     squares (same objective as prf_model.refine).

Step 2 is one big matmul, so fitting 10k vertices costs about as much as
fitting one.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares

# Note: the Gaussian is written out inline below rather than reusing
# prf_model.gaussian_2d, because the bank is built for many candidates at once
# and needs the vectorised (n_candidates, n_pixels) form.


# --------------------------------------------------------------------------- #
# Candidate grid
# --------------------------------------------------------------------------- #
def make_candidate_grid(max_ecc, n_pos=24, sigmas=None, ecc_limit=None):
    """
    Cartesian grid of candidate pRF centres, restricted to the circular
    stimulus aperture (centres outside the aperture are not estimable).

    Returns params (n_cand, 3) = [x0, y0, sigma].
    """
    if sigmas is None:
        # log-spaced: pRF size varies over roughly an order of magnitude
        sigmas = np.exp(np.linspace(np.log(0.2), np.log(max_ecc * 0.8), 12))
    if ecc_limit is None:
        ecc_limit = max_ecc
    lin = np.linspace(-max_ecc, max_ecc, n_pos)
    XX, YY = np.meshgrid(lin, lin)
    inside = np.hypot(XX, YY) <= ecc_limit
    xs, ys = XX[inside], YY[inside]
    params = np.array([(x, y, s) for s in sigmas for x, y in zip(xs, ys)])
    return params


# --------------------------------------------------------------------------- #
# Prediction bank
# --------------------------------------------------------------------------- #
def build_prediction_bank(stim, X, Y, hrf, params, chunk=400, verbose=True):
    """
    stim   : (n_pix, n_pix, T) binary aperture
    X, Y   : (n_pix, n_pix) visual-field coordinates in degrees
    params : (n_cand, 3) candidate [x0, y0, sigma]
    returns preds_z : (n_cand, T) z-scored predicted BOLD timecourses
    """
    n_pix = X.shape[0]
    T = stim.shape[-1]
    S = stim.reshape(n_pix * n_pix, T)          # (P, T)
    xy = np.column_stack([X.ravel(), Y.ravel()])  # (P, 2)

    n_cand = params.shape[0]
    preds = np.empty((n_cand, T), dtype=np.float64)

    for start in range(0, n_cand, chunk):
        stop = min(start + chunk, n_cand)
        p = params[start:stop]
        d2 = ((xy[None, :, 0] - p[:, 0:1]) ** 2 +
              (xy[None, :, 1] - p[:, 1:2]) ** 2)          # (c, P)
        G = np.exp(-d2 / (2 * p[:, 2:3] ** 2))            # (c, P)
        neural = G @ S                                     # (c, T)
        # convolve each row with the HRF, truncate to T
        conv = np.apply_along_axis(
            lambda v: np.convolve(v, hrf)[:T], 1, neural)
        preds[start:stop] = conv
        if verbose:
            print(f"  bank {stop}/{n_cand}", end="\r")
    if verbose:
        print(f"  bank {n_cand}/{n_cand} done      ")

    # z-score each prediction; drop degenerate (all-constant) ones
    mu = preds.mean(axis=1, keepdims=True)
    sd = preds.std(axis=1, keepdims=True)
    good = (sd[:, 0] > 0)
    preds_z = np.zeros_like(preds)
    preds_z[good] = (preds[good] - mu[good]) / sd[good]
    return preds_z, good


# --------------------------------------------------------------------------- #
# Grid fit (all vertices at once)
# --------------------------------------------------------------------------- #
def grid_fit(data, preds_z, params, good=None, chunk=2000, verbose=True):
    """
    data    : (n_vert, T) BOLD timecourses
    preds_z : (n_cand, T) z-scored predictions
    returns best_params (n_vert, 3), ve (n_vert,)

    For z-scored predictor and free gain+intercept, VE == r^2.
    """
    T = data.shape[1]
    dz = data - data.mean(axis=1, keepdims=True)
    sd = dz.std(axis=1, keepdims=True)
    sd[sd == 0] = np.inf                      # flat vertices -> r = 0
    dz = dz / sd

    if good is not None:
        preds_use = preds_z[good]
        params_use = params[good]
    else:
        preds_use, params_use = preds_z, params

    n_vert = data.shape[0]
    best_idx = np.empty(n_vert, dtype=int)
    best_r = np.empty(n_vert, dtype=float)
    for start in range(0, n_vert, chunk):
        stop = min(start + chunk, n_vert)
        r = dz[start:stop] @ preds_use.T / T   # (v, c) correlations
        best_idx[start:stop] = r.argmax(axis=1)
        best_r[start:stop] = r.max(axis=1)
        if verbose:
            print(f"  grid fit {stop}/{n_vert}", end="\r")
    if verbose:
        print(f"  grid fit {n_vert}/{n_vert} done      ")

    best_r = np.clip(best_r, 0, 1)
    return params_use[best_idx], best_r ** 2


# --------------------------------------------------------------------------- #
# Optional nonlinear refinement
# --------------------------------------------------------------------------- #
def _predict_one(stim_flat, xy, hrf, T, x0, y0, s):
    d2 = (xy[:, 0] - x0) ** 2 + (xy[:, 1] - y0) ** 2
    g = np.exp(-d2 / (2 * s ** 2))
    neural = g @ stim_flat
    conv = np.convolve(neural, hrf)[:T]
    sd = conv.std()
    return (conv - conv.mean()) / sd if sd > 0 else conv


def refine_vertices(data, init_params, stim, X, Y, hrf, max_ecc,
                    idx=None, verbose=True):
    """
    Bounded nonlinear refinement for selected vertices (idx). Returns refined
    params and VE. Refining every vertex is slow -- pass idx to refine only
    well-fit ones.
    """
    n_pix = X.shape[0]
    T = stim.shape[-1]
    stim_flat = stim.reshape(n_pix * n_pix, T)
    xy = np.column_stack([X.ravel(), Y.ravel()])
    if idx is None:
        idx = np.arange(data.shape[0])

    out = init_params.copy()
    ve = np.zeros(data.shape[0])
    for n, i in enumerate(idx):
        d = data[i]
        dz = d - d.mean()
        ss_tot = np.sum(dz ** 2)
        if ss_tot == 0:
            continue

        def resid(p):
            pred = _predict_one(stim_flat, xy, hrf, T, p[0], p[1], p[2])
            A = np.vstack([pred, np.ones_like(pred)]).T
            coef, _, _, _ = np.linalg.lstsq(A, d, rcond=None)
            return d - A @ coef

        try:
            res = least_squares(
                resid, x0=init_params[i],
                bounds=([-max_ecc, -max_ecc, 0.1],
                        [max_ecc, max_ecc, max_ecc]),
                method="trf", max_nfev=60)
            out[i] = res.x
            ve[i] = 1 - np.sum(res.fun ** 2) / ss_tot
        except Exception:
            pass
        if verbose and n % 200 == 0:
            print(f"  refine {n}/{len(idx)}", end="\r")
    if verbose:
        print(f"  refine {len(idx)}/{len(idx)} done      ")
    return out, ve
