"""
Time the prediction-bank fitter so that any speed claim in the README has a
reproducible source rather than a remembered number.

Measures, on the real NYU stimulus geometry (100 x 100 x 192, 12.4 deg radius):
  1. building the candidate prediction bank (done once per dataset)
  2. grid-fitting N vertices against that bank
  3. for comparison, the naive per-vertex fitter in prf_model.py, which
     recomputes the stimulus-Gaussian overlap for every candidate and every
     vertex separately

Writes results/benchmark.json.

Usage:
    python experiments/00_benchmark_fitter.py
"""
import os
import sys
import json
import time
import platform
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import prf_model as prf          # noqa: E402
import prf_fast as pf            # noqa: E402

MAX_ECC = 12.4       # deg, NYU stimulus radius (Himmelberg et al. 2021)
BAR_W = 3.1          # deg, NYU bar width
N_PIX = 100          # matches the shipped aperture files
N_STEPS = 24         # steps per sweep
SWEEPS = ["LR", "RL", "BT", "TB", "LR", "RL", "BT", "TB"]   # 8 directions
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def nyu_like_stimulus():
    """Reconstruct a stimulus with the NYU geometry (not the shipped file)."""
    X, Y = prf.make_visual_field(max_ecc=MAX_ECC, n_pix=N_PIX)
    inside = np.hypot(X, Y) <= MAX_ECC
    frames = []
    for d in SWEEPS:
        for c in np.linspace(-MAX_ECC, MAX_ECC, N_STEPS):
            if d == "LR":
                m = np.abs(X - c) <= BAR_W / 2
            elif d == "RL":
                m = np.abs(X + c) <= BAR_W / 2
            elif d == "BT":
                m = np.abs(Y - c) <= BAR_W / 2
            else:
                m = np.abs(Y + c) <= BAR_W / 2
            frames.append((m & inside).astype(float))
    return np.stack(frames, axis=-1), X, Y


def _repeat(fn, n):
    """Run fn n times, return (median, min, max) in seconds.

    Single timings on a shared machine are not reproducible -- repeated runs of
    this script differ by a factor of well over one. Reporting a median and a
    range makes the number honest rather than precise-looking.
    """
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    med = ts[len(ts) // 2] if len(ts) % 2 else 0.5 * (ts[len(ts)//2 - 1] + ts[len(ts)//2])
    return round(med, 4), round(ts[0], 4), round(ts[-1], 4)


def main(n_vertices=300, n_naive=5, n_pos=24, repeats=5):
    rng = np.random.default_rng(0)
    stim, X, Y = nyu_like_stimulus()
    hrf = prf.double_gamma_hrf(tr=1.0)
    T = stim.shape[-1]
    print(f"stimulus {stim.shape}, timepoints {T}; {repeats} repeats per timing")

    # synthetic vertices
    tx = rng.uniform(-9, 9, n_vertices)
    ty = rng.uniform(-9, 9, n_vertices)
    ts_ = rng.uniform(0.5, 5.0, n_vertices)
    data = np.empty((n_vertices, T))
    for i in range(n_vertices):
        data[i] = prf.predict_timecourse(stim, X, Y, tx[i], ty[i], ts_[i], hrf) \
            + rng.normal(0, 0.7, T)

    params = pf.make_candidate_grid(MAX_ECC, n_pos=n_pos)

    bank_med, bank_lo, bank_hi = _repeat(
        lambda: pf.build_prediction_bank(stim, X, Y, hrf, params, verbose=False),
        repeats)
    preds, good = pf.build_prediction_bank(stim, X, Y, hrf, params,
                                           verbose=False)
    grid_med, grid_lo, grid_hi = _repeat(
        lambda: pf.grid_fit(data, preds, params, good, verbose=False), repeats)

    # naive fitter: same idea, but the overlap is recomputed for every vertex
    sig = np.linspace(0.5, 8.0, 6)
    naive_med, naive_lo, naive_hi = _repeat(
        lambda: [prf.grid_search(stim, X, Y, hrf, data[i], n_grid=8, sigmas=sig)
                 for i in range(n_naive)], repeats)
    naive_med, naive_lo, naive_hi = (round(v / n_naive, 4)
                                     for v in (naive_med, naive_lo, naive_hi))

    res = {
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "repeats": repeats,
        "stimulus_shape": list(stim.shape),
        "n_candidates": int(params.shape[0]),
        "n_vertices_fitted": int(n_vertices),
        "bank_build_seconds_median": bank_med,
        "bank_build_seconds_range": [bank_lo, bank_hi],
        "grid_fit_seconds_all_vertices_median": grid_med,
        "grid_fit_seconds_all_vertices_range": [grid_lo, grid_hi],
        "naive_seconds_per_vertex_median": naive_med,
        "naive_seconds_per_vertex_range": [naive_lo, naive_hi],
        "naive_grid_candidates": 8 * 8 * 6,
    }
    print(json.dumps(res, indent=2))
    p = os.path.join(OUT, "benchmark.json")
    with open(p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nsaved -> {p}")
    print("\nNotes: timings vary between runs on the same machine, which is why "
          "a median and a range are reported rather than a single number. "
          f"The naive timing uses a deliberately COARSER grid "
          f"({res['naive_grid_candidates']} candidates vs "
          f"{res['n_candidates']}), so it flatters the naive method; compare "
          "per-vertex cost, not totals.")
    return res


if __name__ == "__main__":
    main()
