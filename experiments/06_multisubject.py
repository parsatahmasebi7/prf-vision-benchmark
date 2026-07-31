"""
Does the position-vs-size agreement asymmetry generalise across hemispheres
and subjects?

Where this sits in the chain of experiments:
  01  synthetic recovery      -> the estimator recovers known pRFs; position is
                                 recovered better than size.
  03  single real fit         -> vs the published vistasoft solution, position
                                 agrees at r ~ .99, size at r ~ .72.
  04  run-count control       -> the size gap is NOT explained by how much data
                                 I used: it plateaus once several runs are
                                 averaged, and the right hemisphere reached
                                 HIGHER size agreement with FEWER runs than the
                                 left.
  05  HRF control             -> tests whether my fixed canonical HRF creates
                                 the size gap.
  06  this script             -> tests whether the asymmetry is a property of
                                 the model or an idiosyncrasy of one hemisphere
                                 of one subject.

The left/right difference found in experiment 04 (gap .235 vs .101 in the same
subject) means the MAGNITUDE of the gap is unstable. Only its DIRECTION
(position agrees better than size) has replicated so far. This script checks
that direction across every available subject and hemisphere, holding the
number of runs FIXED so that data quantity cannot differ between them.

Reference for the predicted asymmetry: Lage-Castellanos, Valente, Senden &
De Martino (2020), Frontiers in Neuroscience 14:825,
DOI 10.3389/fnins.2020.00825 -- goodness-of-fit is far less sensitive to pRF
size than to pRF position, so size is intrinsically the less reliable estimate.

Usage:
    python experiments/06_multisubject.py --dataset ds003787 --n_runs 4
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


def analyse(ds, sub, hemi, n_runs, params, preds, good, stim, X, Y, hrf,
            ve_thresh, max_refine):
    h = "lh" if hemi == "L" else "rh"

    roi_hits = glob.glob(f"{ds}/derivatives/ROIs/{sub}/{h}.ROIs_V1-4.mgz")
    ref_hits = glob.glob(
        f"{ds}/derivatives/prfanalyze-vista/{sub}/**/{h}.sigma.mgz",
        recursive=True)
    run_paths = sorted(glob.glob(
        f"{ds}/derivatives/fmriprep/{sub}/**/func/"
        f"*task-prf*_space-fsnative_hemi-{hemi}.func.mgz", recursive=True))
    if not roi_hits or not ref_hits or len(run_paths) < n_runs:
        return None, (f"skip {sub} {hemi}: roi={bool(roi_hits)} "
                      f"ref={bool(ref_hits)} runs={len(run_paths)}")

    roi = load_mgz(roi_hits[0])
    v1 = np.where(np.round(roi) == 1)[0]
    if len(v1) == 0:
        return None, f"skip {sub} {hemi}: no V1 vertices"

    runs, oks = [], []
    for p in run_paths[:n_runs]:          # FIXED run count across conditions
        ts = load_mgz(p)
        if ts.ndim != 2:
            ts = ts.reshape(ts.shape[0], -1)
        c, ok = clean_run(ts[v1])
        runs.append(c)
        oks.append(ok)
    ok_all = np.all(oks, axis=0)
    data = np.mean(runs, axis=0)
    if data.shape[1] != stim.shape[-1]:
        return None, (f"skip {sub} {hemi}: {data.shape[1]} volumes vs "
                      f"{stim.shape[-1]} stimulus frames")

    est, ve = pf.grid_fit(data, preds, params, good, verbose=False)
    sel = np.where((ve >= ve_thresh) & ok_all)[0]
    if len(sel):
        idx = sel if len(sel) <= max_refine else \
            sel[np.argsort(-ve[sel])[:max_refine]]
        est, ve_r = pf.refine_vertices(data, est, stim, X, Y, hrf, MAX_ECC,
                                       idx=idx, verbose=False)
        ve[idx] = ve_r[idx]

    base = f"{ds}/derivatives/prfanalyze-vista/{sub}/**/{h}."
    ref = {}
    for k in ("sigma", "eccen", "vexpl"):
        hits = sorted(glob.glob(base + k + ".mgz", recursive=True))
        if not hits:
            return None, f"skip {sub} {hemi}: missing reference {k}"
        ref[k] = load_mgz(hits[0])[v1]

    my_ecc = np.hypot(est[:, 0], est[:, 1])
    m = (ve >= ve_thresh) & ok_all & (ref["vexpl"] >= ve_thresh) & \
        np.isfinite(ref["eccen"]) & np.isfinite(ref["sigma"]) & \
        (ref["eccen"] <= MAX_ECC)
    if m.sum() < 50:
        return None, f"skip {sub} {hemi}: only {m.sum()} usable vertices"

    def r(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    row = dict(subject=sub, hemi=hemi, n_runs=n_runs, n_vertices=int(m.sum()),
               r_ecc=r(my_ecc[m], ref["eccen"][m]),
               r_sigma=r(est[m, 2], ref["sigma"][m]),
               median_VE=float(np.median(ve[m])))
    row["gap"] = row["r_ecc"] - row["r_sigma"]
    return row, None


def main(args):
    ds = args.dataset
    subs = sorted({p.split("/")[-1] for p in
                   glob.glob(f"{ds}/derivatives/ROIs/sub-*")})
    print(f"subjects with ROIs on disk: {subs}")
    if not subs:
        raise SystemExit("no subjects found under derivatives/ROIs")

    from scipy.io import loadmat
    ap = sorted(glob.glob(
        f"{ds}/derivatives/stimulus_apertures/**/*run-01_aperture.mat",
        recursive=True))
    if not ap:
        raise SystemExit("no aperture file found")
    stim = loadmat(ap[0])["stimulus"].astype(float)
    X, Y = prf.make_visual_field(max_ecc=MAX_ECC, n_pix=stim.shape[0])
    hrf = prf.double_gamma_hrf(tr=TR)
    print(f"stimulus: {stim.shape}  (aperture shared across subjects)")

    params = pf.make_candidate_grid(MAX_ECC, n_pos=args.n_pos)
    preds, good = pf.build_prediction_bank(stim, X, Y, hrf, params,
                                           verbose=False)
    print(f"prediction bank: {params.shape[0]} candidates (built once)\n")

    rows, skips = [], []
    for sub in subs:
        for hemi in ("L", "R"):
            row, msg = analyse(ds, sub, hemi, args.n_runs, params, preds,
                               good, stim, X, Y, hrf,
                               args.ve_thresh, args.max_refine)
            if row is None:
                print(msg)
                skips.append(msg)
                continue
            rows.append(row)
            print(f"{sub} {hemi}  n={row['n_vertices']:5d}  "
                  f"r_ecc={row['r_ecc']:.3f}  r_sigma={row['r_sigma']:.3f}  "
                  f"gap={row['gap']:.3f}")

    if not rows:
        raise SystemExit("nothing analysed")

    print(f"\n=== ACROSS SUBJECTS / HEMISPHERES ({args.n_runs} runs each) ===")
    print(f"{'subject':16s} {'hemi':>4} {'vertices':>9} {'r_ecc':>7} "
          f"{'r_sigma':>8} {'gap':>7}")
    for row in rows:
        print(f"{row['subject']:16s} {row['hemi']:>4} {row['n_vertices']:9d} "
              f"{row['r_ecc']:7.3f} {row['r_sigma']:8.3f} {row['gap']:7.3f}")

    ecc = np.array([r_["r_ecc"] for r_ in rows])
    sig = np.array([r_["r_sigma"] for r_ in rows])
    gap = ecc - sig
    n_pos_gap = int((gap > 0).sum())
    print(f"\nr_ecc   : mean {ecc.mean():.3f}  sd {ecc.std(ddof=1):.3f}  "
          f"range [{ecc.min():.3f}, {ecc.max():.3f}]")
    print(f"r_sigma : mean {sig.mean():.3f}  sd {sig.std(ddof=1):.3f}  "
          f"range [{sig.min():.3f}, {sig.max():.3f}]")
    print(f"gap     : mean {gap.mean():.3f}  sd {gap.std(ddof=1):.3f}  "
          f"range [{gap.min():.3f}, {gap.max():.3f}]")
    print(f"\nDIRECTION: position agreed better than size in "
          f"{n_pos_gap}/{len(rows)} hemispheres.")
    print("The direction is the claim that replicates; the magnitude varies. "
          "Report the spread, not just the mean.")
    if len(rows) < 4:
        print("NOTE: fewer than 4 hemispheres analysed - this is a case "
              "study, not a generalisation.")

    with open(os.path.join(OUT, "multisubject.json"), "w") as f:
        json.dump({"rows": rows, "skipped": skips,
                   "n_runs": args.n_runs}, f, indent=2)
    _plot(rows)


def _plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{r_['subject'].replace('sub-wlsubj', 's')}-{r_['hemi']}"
              for r_ in rows]
    xs = np.arange(len(rows))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].plot(xs, [r_["r_ecc"] for r_ in rows], "o-", label="eccentricity")
    ax[0].plot(xs, [r_["r_sigma"] for r_ in rows], "s-", label="pRF size")
    ax[0].set_xticks(xs); ax[0].set_xticklabels(labels, rotation=45, ha="right")
    ax[0].set_ylabel("agreement with vistasoft (r)"); ax[0].set_ylim(0, 1)
    ax[0].grid(alpha=.3); ax[0].legend()
    ax[0].set_title("Position vs size agreement per hemisphere")
    ax[1].bar(xs, [r_["r_ecc"] - r_["r_sigma"] for r_ in rows], color="crimson")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(labels, rotation=45, ha="right")
    ax[1].set_ylabel("r(position) - r(size)")
    ax[1].axhline(0, color="k", lw=.8); ax[1].grid(alpha=.3)
    ax[1].set_title("Gap: direction constant, magnitude variable")
    fig.tight_layout()
    p = os.path.join(OUT, "multisubject.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    print(f"\nsaved figure -> {p}")


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--dataset", default="ds003787")
    ap_.add_argument("--n_runs", type=int, default=4,
                     help="runs per hemisphere, held FIXED across conditions")
    ap_.add_argument("--n_pos", type=int, default=24)
    ap_.add_argument("--ve_thresh", type=float, default=0.10)
    ap_.add_argument("--max_refine", type=int, default=3000)
    main(ap_.parse_args())
