"""
Cross-check the numbers quoted in the README prose against the results JSON.

check_readme.py verifies that every tag resolves and that table values appear in
the file they cite. This script does the harder thing: it takes the specific
claims made in the prose -- the ones a reader would quote back at you -- and
recomputes them from the JSON files, then reports agreement or disagreement.

Run after all experiments have been run locally:
    python audit_numbers.py
"""
import os
import json
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(ROOT, "results")

ok, bad, skipped = [], [], []


def get(fname):
    p = os.path.join(R, fname)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def claim(label, stated, computed, tol=0.0015):
    if computed is None:
        skipped.append(f"{label}: no data on disk")
        return
    if abs(stated - computed) <= tol:
        ok.append(f"{label}: README says {stated}, data gives {computed:.4f}")
    else:
        bad.append(f"{label}: README says {stated}, data gives {computed:.4f}"
                   f"  (difference {abs(stated - computed):.4f})")


syn = get("synthetic_recovery.json")
b = get("benchmark.json")
r3 = get("real_fit_sub-wlsubj001_L.json")
r4L = get("runcount_sub-wlsubj001_L.json")
r4R = get("runcount_sub-wlsubj001_R.json")
r5 = get("hrf_sensitivity_sub-wlsubj001_L.json")
r6 = get("multisubject.json")

# ---- Experiment 01 -------------------------------------------------------
if syn:
    for k, v in (("r_x0", 0.996), ("r_y0", 0.995),
                 ("r_eccentricity", 0.978), ("r_sigma", 0.848)):
        claim(f"01 {k}", v, syn.get(k))

# ---- Experiment 03 -------------------------------------------------------
if r3:
    claim("03 r x", 0.992, r3.get("r_x_vs_vista_x"))
    claim("03 r y", 0.984, r3.get("r_y_vs_vista_y"))
    claim("03 r eccentricity", 0.986, r3.get("r_eccentricity_vs_vista"))
    claim("03 r sigma", 0.724, r3.get("r_sigma_vs_vista"))
    claim("03 slope mine", 0.106, r3.get("size_vs_ecc_slope_mine"))
    claim("03 slope vista", 0.181, r3.get("size_vs_ecc_slope_vista"))

# ---- Experiment 04: the prose claims --------------------------------------
if r4L:
    by_n = {row["n_runs"]: row for row in r4L}
    claim("04 L gap at 1 run", 0.409,
          by_n[1]["r_ecc"] - by_n[1]["r_sigma"] if 1 in by_n else None)
    claim("04 L gap at 12 runs", 0.235,
          by_n[12]["r_ecc"] - by_n[12]["r_sigma"] if 12 in by_n else None)
    if 8 in by_n and 12 in by_n:
        claim("04 L r_sigma change 8->12", 0.009,
              by_n[12]["r_sigma"] - by_n[8]["r_sigma"])
        claim("04 L r_ecc at 8 runs", 0.991, by_n[8]["r_ecc"])
    claim("04 L r_sigma at 12 runs", 0.761,
          by_n[12]["r_sigma"] if 12 in by_n else None)

if r4R:
    by_n = {row["n_runs"]: row for row in r4R}
    top = max(by_n)
    if top != 11:
        bad.append(f"04 R: README says 11 runs, data has {top}")
    else:
        ok.append("04 R: 11 runs, as stated")
    claim("04 R r_ecc", 0.995, by_n[top]["r_ecc"])
    claim("04 R r_sigma", 0.893, by_n[top]["r_sigma"])
    claim("04 R gap", 0.101, by_n[top]["r_ecc"] - by_n[top]["r_sigma"])

if r4L and r4R:
    gL = {r["n_runs"]: r["r_ecc"] - r["r_sigma"] for r in r4L}
    gR = {r["n_runs"]: r["r_ecc"] - r["r_sigma"] for r in r4R}
    if 12 in gL and max(gR) in gR:
        claim("04 gap ratio L/R", 2.3, gL[12] / gR[max(gR)], tol=0.05)

# ---- Experiment 05 -------------------------------------------------------
if r5:
    gaps = {row["hrf"]: row["gap"] for row in r5}
    best = min(gaps, key=gaps.get)
    claim("05 smallest gap", 0.184, gaps[best])
    if best != "peak=7":
        bad.append(f"05: README says the smallest gap is at peak=7, "
                   f"data says {best}")
    else:
        ok.append("05: smallest gap at peak=7, as stated")

    plaus = ["canonical", "peak=5", "peak=7", "undershoot=0.15", "undershoot=0.5"]
    sub = [row for row in r5 if row["hrf"] in plaus]
    if len(sub) == len(plaus):
        e = [row["r_ecc"] for row in sub]
        s = [row["r_sigma"] for row in sub]
        claim("05 r_ecc range (plausible)", 0.0107, max(e) - min(e))
        claim("05 r_sigma range (plausible)", 0.1288, max(s) - min(s))
        # Quoted as "about 12 times" in the README. The tolerance is wide on
        # purpose: this ratio divides by a range of ~0.01, so it is highly
        # sensitive to how the inputs are rounded.
        claim("05 ratio of ranges (README says ~12)", 12.0,
              (max(s) - min(s)) / (max(e) - min(e)), tol=0.5)
    med = [row["median_sigma_mine"] for row in r5]
    claim("05 min median sigma", 0.82, min(med), tol=0.006)
    claim("05 max median sigma", 2.97, max(med), tol=0.006)
    claim("05 reference median sigma", 1.23,
          r5[0].get("median_sigma_ref"), tol=0.006)

# ---- Experiment 06 -------------------------------------------------------
if r6:
    rows = r6["rows"] if isinstance(r6, dict) else r6
    e = [row["r_ecc"] for row in rows]
    s = [row["r_sigma"] for row in rows]
    g = [a - b_ for a, b_ in zip(e, s)]
    n = len(rows)
    if n != 6:
        bad.append(f"06: README says 6 hemispheres, data has {n}")
    else:
        ok.append("06: 6 hemispheres, as stated")
    import statistics as st
    claim("06 r_ecc mean", 0.956, st.mean(e))
    claim("06 r_ecc sd", 0.052, st.stdev(e))
    claim("06 r_sigma mean", 0.659, st.mean(s))
    claim("06 r_sigma sd", 0.146, st.stdev(s))
    claim("06 gap mean", 0.297, st.mean(g))
    claim("06 gap sd", 0.113, st.stdev(g))
    claim("06 gap min", 0.181, min(g))
    claim("06 gap max", 0.474, max(g))
    claim("06 sd ratio", 2.8, st.stdev(s) / st.stdev(e), tol=0.05)
    wins = sum(1 for a, b_ in zip(e, s) if a > b_)
    if wins != n:
        bad.append(f"06: README says position beat size in {n}/{n}, "
                   f"data says {wins}/{n}")
    else:
        ok.append(f"06: position beat size in {wins}/{n}, as stated")

# ---- consistency between experiments -------------------------------------
if r3 and r6:
    rows = r6["rows"] if isinstance(r6, dict) else r6
    m = [row for row in rows
         if row["subject"] == "sub-wlsubj001" and row["hemi"] == "L"]
    if m:
        if r3.get("n_compared") != m[0]["n_vertices"]:
            bad.append(
                f"03 and 06 disagree on sub-wlsubj001 L vertex count: "
                f"{r3.get('n_compared')} vs {m[0]['n_vertices']} — both are "
                f"4-run V1 fits and should match")
        else:
            ok.append(f"03 and 06 agree on vertex count "
                      f"({r3.get('n_compared')}) for the same fit")

# ---- report --------------------------------------------------------------
print(f"{len(ok)} claim(s) verified against the data")
for line in ok:
    print(f"  ok      {line}")
if skipped:
    print(f"\n{len(skipped)} skipped (run the experiment first):")
    for line in skipped:
        print(f"  skip    {line}")
if bad:
    print(f"\n{len(bad)} MISMATCH(ES):")
    for line in bad:
        print(f"  MISMATCH {line}")
    sys.exit(1)
print("\nEvery prose number checked matches the data.")
