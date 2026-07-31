"""
Transparent 2D-Gaussian population receptive field (pRF) model.

Everything here is hand-written on top of numpy/scipy so that every step is
inspectable and defensible in an interview. No black-box pRF toolbox is called.

The pipeline mirrors Dumoulin & Wandell (2008):
    neural(t)   = sum_xy  stimulus(x,y,t) * gaussian(x,y ; x0,y0,sigma)
    predicted   = beta * conv(neural, HRF) + baseline
Parameters (x0, y0, sigma, beta, baseline) are estimated per voxel by a coarse
grid search followed by a bounded nonlinear refinement.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares


# --------------------------------------------------------------------------- #
# Visual field + stimulus
# --------------------------------------------------------------------------- #
def make_visual_field(max_ecc: float = 8.0, n_pix: int = 41):
    """Return (X, Y) meshgrid of visual-field coordinates in degrees."""
    lin = np.linspace(-max_ecc, max_ecc, n_pix)
    X, Y = np.meshgrid(lin, lin)
    return X, Y


def make_bar_stimulus(X, Y, n_steps_per_sweep: int = 16, bar_width: float = 2.0):
    """
    Build a sweeping-bar aperture stimulus: 4 bar orientations
    (L->R, R->L, B->T, T->B), each swept across the field.

    Returns stim of shape (n_pix, n_pix, T) with values in {0,1}.
    """
    n_pix = X.shape[0]
    max_ecc = X.max()
    frames = []
    directions = ["LR", "RL", "BT", "TB"]
    centers = np.linspace(-max_ecc, max_ecc, n_steps_per_sweep)
    for d in directions:
        for c in centers:
            if d == "LR":
                mask = np.abs(X - c) <= bar_width / 2
            elif d == "RL":
                mask = np.abs(X + c) <= bar_width / 2
            elif d == "BT":
                mask = np.abs(Y - c) <= bar_width / 2
            else:  # TB
                mask = np.abs(Y + c) <= bar_width / 2
            frames.append(mask.astype(float))
    stim = np.stack(frames, axis=-1)  # (n_pix, n_pix, T)
    return stim


# --------------------------------------------------------------------------- #
# HRF
# --------------------------------------------------------------------------- #
def double_gamma_hrf(tr: float = 1.0, length: float = 32.0):
    """Canonical SPM double-gamma HRF sampled at TR."""
    from scipy.stats import gamma
    t = np.arange(0, length, tr)
    peak = gamma.pdf(t, 6)          # response
    undershoot = gamma.pdf(t, 16)   # undershoot
    hrf = peak - 0.35 * undershoot
    hrf /= hrf.sum()
    return hrf


# --------------------------------------------------------------------------- #
# Forward model
# --------------------------------------------------------------------------- #
def gaussian_2d(X, Y, x0, y0, sigma):
    return np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * sigma ** 2))


def predict_timecourse(stim, X, Y, x0, y0, sigma, hrf):
    """Neural overlap -> HRF convolution. Returns unit-scaled prediction (T,)."""
    g = gaussian_2d(X, Y, x0, y0, sigma)
    neural = np.tensordot(stim, g, axes=([0, 1], [0, 1]))  # (T,)
    conv = np.convolve(neural, hrf)[: neural.shape[0]]
    # z-score to decouple shape from beta/baseline (fit those linearly later)
    if conv.std() > 0:
        conv = (conv - conv.mean()) / conv.std()
    return conv


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def _linear_fit(pred, data):
    """Solve data ~= beta*pred + baseline. Return (beta, baseline, residual)."""
    A = np.vstack([pred, np.ones_like(pred)]).T
    coef, _, _, _ = np.linalg.lstsq(A, data, rcond=None)
    beta, baseline = coef
    resid = data - A @ coef
    return beta, baseline, resid


def grid_search(stim, X, Y, hrf, data, n_grid: int = 12, sigmas=None):
    """Coarse grid over (x0, y0, sigma). Returns best (x0,y0,sigma,var_exp)."""
    if sigmas is None:
        sigmas = np.linspace(0.5, 6.0, 8)
    max_ecc = X.max()
    grid = np.linspace(-max_ecc * 0.9, max_ecc * 0.9, n_grid)
    ss_tot = np.sum((data - data.mean()) ** 2)
    best = (0.0, 0.0, 1.0, -np.inf)
    for x0 in grid:
        for y0 in grid:
            for s in sigmas:
                pred = predict_timecourse(stim, X, Y, x0, y0, s, hrf)
                _, _, resid = _linear_fit(pred, data)
                ve = 1 - np.sum(resid ** 2) / ss_tot
                if ve > best[3]:
                    best = (x0, y0, s, ve)
    return best


def refine(stim, X, Y, hrf, data, x0, y0, s):
    """Bounded nonlinear refinement of (x0, y0, sigma)."""
    max_ecc = X.max()
    ss_tot = np.sum((data - data.mean()) ** 2)

    def resid_fn(p):
        pred = predict_timecourse(stim, X, Y, p[0], p[1], p[2], hrf)
        _, _, r = _linear_fit(pred, data)
        return r

    res = least_squares(
        resid_fn, x0=[x0, y0, s],
        bounds=([-max_ecc, -max_ecc, 0.2], [max_ecc, max_ecc, 8.0]),
        method="trf", max_nfev=200,
    )
    ve = 1 - np.sum(res.fun ** 2) / ss_tot
    return res.x[0], res.x[1], res.x[2], ve


def fit_voxel(stim, X, Y, hrf, data, **kw):
    x0, y0, s, _ = grid_search(stim, X, Y, hrf, data, **kw)
    return refine(stim, X, Y, hrf, data, x0, y0, s)


# --------------------------------------------------------------------------- #
# Derived quantities
# --------------------------------------------------------------------------- #
def to_polar(x0, y0):
    ecc = np.hypot(x0, y0)
    ang = np.arctan2(y0, x0)
    return ecc, ang
