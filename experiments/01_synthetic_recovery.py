"""
Synthetic pRF recovery experiment.

We simulate BOLD timecourses from a population of voxels with *known* pRF
parameters, add measurement noise, then fit the model and check how well we
recover ground truth. This validates the estimator before touching real data
and demonstrates that the model mechanics are understood, not just invoked.

Run:  python experiments/01_synthetic_recovery.py
Output: results/synthetic_recovery.png  and printed recovery correlations.
"""
import os
import sys
import json
import platform
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import prf_model as prf  # noqa: E402

RNG = np.random.default_rng(42)
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def main(n_voxels=40, noise_sd=0.5):
    X, Y = prf.make_visual_field(max_ecc=8.0, n_pix=41)
    stim = prf.make_bar_stimulus(X, Y, n_steps_per_sweep=16, bar_width=2.0)
    hrf = prf.double_gamma_hrf(tr=1.0)
    T = stim.shape[-1]
    print(f"stimulus: {stim.shape}, timepoints={T}")

    # ground-truth pRFs sampled across the visual field
    true_x = RNG.uniform(-6, 6, n_voxels)
    true_y = RNG.uniform(-6, 6, n_voxels)
    true_s = RNG.uniform(0.8, 4.0, n_voxels)

    rec_x, rec_y, rec_s, rec_ve = [], [], [], []
    for i in range(n_voxels):
        clean = prf.predict_timecourse(stim, X, Y, true_x[i], true_y[i],
                                       true_s[i], hrf)
        data = clean + RNG.normal(0, noise_sd, T)
        xh, yh, sh, ve = prf.fit_voxel(stim, X, Y, hrf, data)
        rec_x.append(xh); rec_y.append(yh); rec_s.append(sh); rec_ve.append(ve)
        print(f"voxel {i:2d}  true=({true_x[i]:+.1f},{true_y[i]:+.1f},"
              f"{true_s[i]:.1f})  est=({xh:+.1f},{yh:+.1f},{sh:.1f})  VE={ve:.2f}")

    rec_x = np.array(rec_x); rec_y = np.array(rec_y); rec_s = np.array(rec_s)
    true_ecc = np.hypot(true_x, true_y)
    rec_ecc = np.hypot(rec_x, rec_y)

    def r(a, b):
        return np.corrcoef(a, b)[0, 1]

    print("\n=== recovery correlations (ground truth vs estimate) ===")
    print(f"x0     r = {r(true_x, rec_x):.3f}")
    print(f"y0     r = {r(true_y, rec_y):.3f}")
    print(f"sigma  r = {r(true_s, rec_s):.3f}")
    print(f"ecc    r = {r(true_ecc, rec_ecc):.3f}")

    _plot(true_x, rec_x, true_y, rec_y, true_s, rec_s, true_ecc, rec_ecc)

    res = {
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": 42,
        "n_voxels": int(n_voxels),
        "noise_sd": float(noise_sd),
        "r_x0": round(float(r(true_x, rec_x)), 3),
        "r_y0": round(float(r(true_y, rec_y)), 3),
        "r_sigma": round(float(r(true_s, rec_s)), 3),
        "r_eccentricity": round(float(r(true_ecc, rec_ecc)), 3),
        "median_variance_explained": round(float(np.median(rec_ve)), 3),
    }
    p = os.path.join(OUT, "synthetic_recovery.json")
    with open(p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved results  -> {p}")
    return res


def _plot(tx, rx, ty, ry, ts, rs, te, re):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    for a, (t, e, name) in zip(
        ax,
        [(tx, rx, "x0 (deg)"), (ty, ry, "y0 (deg)"),
         (ts, rs, "sigma (deg)"), (te, re, "eccentricity (deg)")],
    ):
        a.scatter(t, e, s=28, alpha=0.75, edgecolor="k", linewidth=0.4)
        lo = min(t.min(), e.min()); hi = max(t.max(), e.max())
        a.plot([lo, hi], [lo, hi], "r--", lw=1)
        a.set_xlabel(f"true {name}"); a.set_ylabel(f"recovered {name}")
        a.set_title(f"r = {np.corrcoef(t, e)[0,1]:.3f}")
    fig.suptitle("Synthetic pRF recovery: ground truth vs estimate", y=1.02)
    fig.tight_layout()
    p = os.path.join(OUT, "synthetic_recovery.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    print(f"\nsaved figure -> {p}")


if __name__ == "__main__":
    main()
