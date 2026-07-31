# Benchmarking a from-scratch pRF model against vistasoft

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21726011.svg)](https://doi.org/10.5281/zenodo.21726011)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Archived on Zenodo, which states that this DOI represents all versions and always
resolves to the latest one **[L: zenodo21726011]**. Licensed MIT
**[C: LICENSE]**.

## Sourcing convention

Every claim below carries one of four tags. The only untagged material is the
directory listing under **Layout**, the shell commands under **Running it**, and
the reference list, all of which are checkable directly against the repository.

- **[M: file]** — a measurement I made. The file named is the output it was
  written to, under `results/`. Re-run the script that produced it and the same
  value comes back.
- **[L: key]** — a claim from the literature or from dataset documentation. The
  key refers to an entry in `SOURCES.md`, which records the DOI, exactly which
  parts of that source I read, what is claimed from it, and what is deliberately
  not claimed from it. `check_readme.py` fails if a tag names a key that is not
  in `SOURCES.md`, or if a key is listed there that no tag uses.
- **[C: file]** — a claim about what my own code does. The file named contains it.
- **[I]** — inference, judgement, or a statement of my own reasoning. Not a
  measurement and not from a source. Every one is repeated in
  **Inferences and judgements** at the end.

---

I wrote a population receptive field (pRF) model in numpy and scipy with no pRF
toolbox anywhere in it — in particular not vistasoft, which is the reference I
compare against and which I have never read the source of **[L: vistasoft]**
**[C: the only third-party imports in `src/` are numpy,
`scipy.optimize.least_squares` and `scipy.stats.gamma`; the experiment scripts
additionally use nibabel to read `.mgz`/`.nii.gz`, `scipy.io.loadmat` to read the
stimulus apertures, and matplotlib to draw figures — none of these fit pRFs]**,
and compared it against the vistasoft
pRF solutions distributed with the NYU Retinotopy dataset on OpenNeuro,
`ds003787` **[C: experiments/03_fit_real.py loads those solutions and correlates
against them]**. That dataset's README describes
`derivatives/prfanalyze-vista` as holding the vistasoft pRF model output per
subject on the fsnative surface, as `eccen.mgz`, `sigma.mgz`, `angle.mgz`,
`angle_adj.mgz`, `vexpl.mgz`, `x.mgz` and `y.mgz`, and describes
`derivatives/ROIs` as holding V1, V2, V3 and hV4 ROIs drawn on the fsnative
surface **[L: ds003787]**.

Across 6 hemispheres from 3 subjects, agreement with that reference was higher
for pRF position than for pRF size in every hemisphere **[M: multisubject.json]**.
**[I]** Experiments 04, 05 and 06 were each an attempt to explain that gap away as
an artifact of my own setup **[C: experiments/04_runcount_experiment.py,
05_hrf_sensitivity.py, 06_multisubject.py]**. Data quantity did not account for
it **[M: runcount_sub-wlsubj001_L.json, runcount_sub-wlsubj001_R.json]**, and it
appeared in all six hemispheres **[M: multisubject.json]**. The HRF control is
only a partial test: the reference fits its HRF and I do not, and Experiment 05
sweeps fixed HRFs rather than fitting one **[L: HKB2021pre sec. 2.6;
C: src/prf_model.py — `double_gamma_hrf`]**. **[I]** So the HRF remains a live
alternative explanation for part of the gap; see Limitations.

---

## The model

```
neural(t)  = sum_xy  stimulus(x,y,t) * gaussian(x,y ; x0, y0, sigma)
predicted  = beta * conv(neural, HRF) + baseline
```

Dumoulin & Wandell (2008) introduced this approach, computing a pRF model from
responses to a wide range of stimuli and reporting quantitative pRF size
estimates in medial, lateral and ventral occipital regions of human visual cortex
**[L: DW2008]**.

Per vertex, `(x0, y0, sigma)` are estimated by grid search followed by bounded
nonlinear refinement with `scipy.optimize.least_squares`, and `(beta, baseline)`
are solved by least squares at each step **[C: src/prf_model.py — `grid_search`,
`refine`, `_linear_fit`]**. The HRF is a double-gamma
**[C: src/prf_model.py — `double_gamma_hrf`]**.

That per-vertex path is used only by Experiment 01 **[C: experiments/01_synthetic_recovery.py
calls `prf.fit_voxel`]**. Every real-data experiment uses `src/prf_fast.py`
instead, which precomputes one bank of candidate predictions and reuses it across
vertices so the grid search becomes a single matrix product
**[C: src/prf_fast.py — `build_prediction_bank`, `grid_fit`, `refine_vertices`;
the HRF is passed in as a fixed argument and never fitted]**.

Timed on Linux/aarch64 with numpy 2.2.6, on a stimulus built to the NYU geometry,
median of 5 repeats: the bank of 4896 candidates builds once in about 1 s, after
which grid-fitting 300 vertices against all 4896 candidates takes about 0.014 s.
The naive per-vertex fitter takes about 0.67 s **per vertex**, and that is on a
deliberately coarser 384-candidate grid **[M: benchmark.json, fields
`bank_build_seconds_median`, `grid_fit_seconds_all_vertices_median`,
`naive_seconds_per_vertex_median`]**.

**[I]** I report these to one or two significant figures on purpose. Repeated
runs of the same script on the same machine varied by up to about 50% for the
bank build **[M: benchmark.json, `bank_build_seconds_range`]**, so a more precise
figure would be false precision. The comparison that survives the noise is
structural rather than numerical: the bank is built once for the whole dataset
**[C: src/prf_fast.py — `build_prediction_bank`, whose output `grid_fit` reuses
for every vertex]**, while the naive cost is paid again for each vertex
**[C: src/prf_model.py — `grid_search` recomputes the stimulus-Gaussian overlap
on every call]**.
Running `experiments/00_benchmark_fitter.py` overwrites `benchmark.json` with
your own machine's numbers **[C: experiments/00_benchmark_fitter.py]**.

## The data

NYU Retinotopy Dataset, OpenNeuro `ds003787`, licence CC0, DOI
10.18112/openneuro.ds003787.v1.0.1 **[L: ds003787]**. Its README describes raw and fMRIPrep-preprocessed
functional data on the fsnative and fsaverage surfaces, FreeSurfer output,
vistasoft pRF output, V1–hV4 ROIs and Bayesian-inferred retinotopic maps
**[L: ds003787]**.

Stimulus and acquisition parameters come from the accompanying paper, published as
Himmelberg et al. (2021), NeuroImage 244:118609 **[L: HKB2021]**, rather than from
assumption. I read them in the version 4 preprint, so every section number quoted
below refers to that version **[L: HKB2021pre]**. The authors state that
the stimulus image pattern was windowed within a circular aperture of 12.4°
radius and revealed through a bar aperture sweeping the screen in 24 equal steps,
once per second, synchronised to MR acquisition at TR 1 s; that the bar aperture
was 3.1° wide, one eighth of the 24.8° full stimulus extent; and that the bar
swept in 8 directions **[L: HKB2021pre sec. 2.3]**.

On field strength: the paper describes the two datasets it compares as differing
in field strength, 3T versus 7T **[L: HKB2021pre]**, and the session identifiers
in this dataset are `ses-nyu3t01` **[M: directory listing on disk]**. **[I]** I
read those together as meaning the NYU data are 3T; I did not find a single
sentence stating it outright in the passages I read.

8 × 24 = 192 volumes per run **[M: arithmetic on the two cited stimulus
parameters]**. The aperture files distributed with the dataset are
100 × 100 × 192 and the fsnative BOLD files for sub-wlsubj001 are 192695 × 192
**[M: read with nibabel and scipy.io.loadmat from the downloaded files]**. `experiments/03_fit_real.py` compares the stimulus frame count against
the BOLD volume count at runtime and exits if they differ
**[C: experiments/03_fit_real.py]**. **[I]** I added that check because a
mismatch would not raise an error on its own and would rescale every resulting
map.

Run 01's aperture is byte-identical to run 02's and to run 03's for
sub-wlsubj001 **[M: two `numpy.array_equal` comparisons over the loaded arrays;
run 04 was loaded but not compared, and runs 05–12 were not checked]**. **[I]** I
took that as sufficient evidence that the aperture is constant across runs, which
is why the runs are averaged rather than concatenated
**[C: experiments/03_fit_real.py averages runs and loads only the run-01
aperture]**. A full check across all runs would be one line and is not done.

## The reference pipeline

**[I]** Knowing what the reference actually did matters for reading every
comparison below, so these are its documented properties. All are from the paper
**[L: HKB2021pre]**, with
the section given per item.

- Between 4 and 12 functional EPI runs were acquired per participant
  **[L: HKB2021pre, MRI acquisition section]**.
- For each participant, the time-series across all preprocessed scans with the
  same stimulus were averaged into a participant-averaged time-series, which was
  then converted to BOLD percent signal change before fitting
  **[L: HKB2021pre sec. 2.6.1]**. *(My pipeline converts each run to percent
  signal change and detrends it, then averages the runs — the same two operations
  but in the opposite order **[C: experiments/03_fit_real.py — `percent_signal_change`
  and `detrend_linear` are applied per run inside the loop, then the runs are
  averaged]** **[C: experiments/04_runcount_experiment.py — the same, via
  `clean_run`]**.
  **[I]** Both operations are linear, so I expect the order not to matter, but I
  have not verified that on these data.)*
- The pRF is a circular 2D Gaussian parameterised by `x`, `y`, `σ`, multiplied
  pointwise by the stimulus aperture and convolved with an HRF, following
  Dumoulin & Wandell (2008) **[L: HKB2021pre sec. 2.6, citing DW2008]**.
- **The HRF is parameterised by 5 values describing a difference of two gamma
  functions, and it is fitted, not fixed.** It is assumed constant across
  vertices within a participant but differs between participants
  **[L: HKB2021pre sec. 2.6]**.
- Fitting is multi-stage coarse-to-fine: data decimated by two for a brute-force
  grid search, a second-stage search on the full time-series, then pRF parameters
  held fixed while HRF parameters are fitted, then HRF held fixed while pRF
  parameters are refitted **[L: HKB2021pre sec. 2.6]**.
- Implemented via the `prf-analyze-vista` Docker container
  (github.com/vistalab/prfmodel; Lerma-Usabiaga et al., 2020)
  **[L: HKB2021pre sec. 2.6]**.

Two differences from my implementation follow. The reference fits the HRF per
participant **[L: HKB2021pre sec. 2.6]** while I hold a canonical double-gamma
fixed **[C: src/prf_model.py — `double_gamma_hrf`]**, and the reference refits pRF
parameters after the HRF fit **[L: HKB2021pre sec. 2.6]** whereas my fitter has
no such stage **[C: src/prf_fast.py — `grid_fit` then `refine_vertices`, both with
the HRF held constant]**. **[I]** Both are revisited in Experiment 05 and in
Limitations.

---

## Experiment 01 — recovery from known ground truth

40 simulated vertices with pRF parameters I set myself, plus Gaussian noise,
refitted **[C: experiments/01_synthetic_recovery.py]**:

| parameter | recovery r |
|---|---|
| x0 | 0.996 |
| y0 | 0.995 |
| eccentricity | 0.978 |
| sigma | 0.848 |

**[M: synthetic_recovery.json, fields `r_x0`, `r_y0`, `r_eccentricity`,
`r_sigma`; the figure is synthetic_recovery.png]**. The random seed is fixed
**[C: experiments/01_synthetic_recovery.py — `RNG = np.random.default_rng(42)`]**
and the four values above were identical when run on macOS/ARM and on
Linux/aarch64 **[M: terminal output on both machines; the platform, Python and
numpy versions of whichever run wrote the file are stored in it]**.

Lage-Castellanos, Valente, Senden & De Martino (2020) report that the estimate of
the pRF mean has been proven highly reliable while the estimate of pRF size has
been shown not to be consistent within or between subjects, and attribute this to
an inherent property of the Gaussian pRF model: goodness of fit is less sensitive
to variations in pRF size than to variations in the pRF mean
**[L: LC2020]**.

## Experiment 03 — first fit to real data

sub-wlsubj001, left hemisphere, V1 vertices only, 4 runs
**[M: `n_runs` field in real_fit_sub-wlsubj001_L.json]**, against the shipped
vistasoft solution. V1 is selected as label 1 in the shipped ROI file, and the
script fits whichever runs are present on disk rather than taking a run count as
an argument **[C: experiments/03_fit_real.py — `np.round(roi) == 1` on
`lh.ROIs_V1-4.mgz`, then a glob over `*hemi-L.func.mgz`]**:

| quantity | agreement with vistasoft |
|---|---|
| x | 0.992 |
| y | 0.984 |
| eccentricity | 0.986 |
| sigma | 0.724 |

**[M: real_fit_sub-wlsubj001_L.json]**. Size-versus-eccentricity slope: 0.106 for
my fit, 0.181 for vistasoft **[M: same file]**.

Himmelberg et al. describe the expected retinotopic organisation in these maps as
including pRF sizes that increase with eccentricity while scaling to be larger in
higher-order areas **[L: HKB2021pre, results text]**. **[I]** I treated the sign of that slope as the
pass/fail check on my pipeline before looking at anything else.

## Experiment 04 — control: data quantity

Twelve runs exist for this subject and hemisphere **[M: file listing after
download; `runs available: 12` printed by experiments/04_runcount_experiment.py]**,
and Experiment 03 had run before the rest were downloaded, so it used four
**[M: `n_runs` field in real_fit_sub-wlsubj001_L.json]**.
The reference averaged the time-series across all preprocessed scans with the
same stimulus **[L: HKB2021pre sec. 2.6.1]**, so the 12-run row below
is the run-matched comparison for the left hemisphere and the 11-run right
hemisphere result is run-matched for that hemisphere. **[I]** Using less data than
the reference is an obvious way to manufacture a size gap, so it had to be ruled
out before anything else was claimed.

Left hemisphere **[M: runcount_sub-wlsubj001_L.json]**. The `gap` column is
`r_ecc − r_sigma`, stored in the same file **[C: experiments/04_runcount_experiment.py
writes `row["gap"]`]**:

| runs | r_ecc | r_sigma | gap |
|---|---|---|---|
| 1 | 0.967 | 0.558 | 0.409 |
| 2 | 0.970 | 0.651 | 0.319 |
| 4 | 0.986 | 0.724 | 0.262 |
| 8 | 0.991 | 0.752 | 0.238 |
| 12 | 0.995 | 0.761 | 0.235 |

The gap decreases as runs are added, from 0.409 at one run to 0.235 at twelve
**[M: same file]**. Going from 8 to 12 runs — 50% more data — changed r_sigma by
0.009, while r_ecc was already 0.991 at 8 runs **[M: same file, arithmetic]**.
**[I]** My earlier description of the gap as structural was therefore wrong, and
I revised it.

Right hemisphere, same subject, 11 runs: r_ecc 0.995, r_sigma 0.893, gap 0.101
**[M: runcount_sub-wlsubj001_R.json]**. Eleven rather than twelve because
`run-03` for hemi-R is absent from the dataset: the download tool reports that
path as not found and offers only the corresponding `sbref` file as a near match
**[M: openneuro-py error output against the ds003787 file index]**.

So the right hemisphere reached r_sigma 0.893 from 11 runs while the left reached
0.761 from 12 **[M: both files]**, and the gap differs by a factor of 2.3 between
hemispheres of one subject **[M: 0.235 / 0.101, arithmetic]**.

## Experiment 05 — control: the HRF

The reference fits a 5-parameter HRF per participant
**[L: HKB2021pre sec. 2.6]**; I hold one fixed
**[C: src/prf_model.py — `double_gamma_hrf`]**. **[I]** That difference is real,
so the question this experiment asks is how much of the size gap a fixed-HRF
choice can account for. All 12 left-hemisphere runs **[M: `V1 vertices: 2912
runs: 12` printed by the script]**, refitted under a family of fixed HRFs
**[C: experiments/05_hrf_sensitivity.py — `hrf_variant`, called once per entry in
the `variants` list]**:

| HRF | r_ecc | r_sigma | gap | median sigma, mine vs ref |
|---|---|---|---|---|
| canonical | 0.995 | 0.761 | 0.235 | 0.95 vs 1.23 |
| peak=4 | 0.974 | 0.719 | 0.255 | 1.09 |
| peak=5 | 0.989 | 0.780 | 0.209 | 0.88 |
| peak=7 | 0.984 | 0.800 | 0.184 | 1.85 |
| peak=8 | 0.937 | 0.552 | 0.384 | 2.97 |
| undershoot=0 | 0.994 | 0.579 | 0.415 | 0.82 |
| undershoot=0.15 | 0.995 | 0.672 | 0.323 | 0.93 |
| undershoot=0.5 | 0.994 | 0.790 | 0.205 | 0.88 |

**[M: hrf_sensitivity_sub-wlsubj001_L.json]**. The smallest gap across the family
is 0.184, at peak=7 **[M: same file]**.

**[I]** Taking canonical, peak 5–7 and undershoot 0.15–0.5 as the physiologically
plausible subset — my judgement, not taken from a source — r_ecc spans
0.984–0.995 and r_sigma spans 0.672–0.800 **[M: same file]**. Those are ranges of
0.0107 and 0.1288, so size agreement moves about **12 times** as far as position
agreement across the same set of HRFs **[M: computed from the unrounded values in
that file by audit_numbers.py]**. **[I]** I quote that factor to two significant
figures because dividing by a range as small as 0.01 makes it sensitive to
rounding: the same division on values rounded to three decimals gives 11.6, and
neither figure deserves more precision than "roughly an order of magnitude".

Median sigma across the full family runs from 0.82° to 2.97°, against a reference
median of 1.23° **[M: same file]**. **[I]** I read that as meaning an absolute pRF
size cannot be reported from these data without also fixing an HRF; I have not
shown this formally.

**[I]** What this experiment does *not* establish: sweeping one parameter of a
fixed HRF is not the same as fitting five of them to the data, which is what the
reference does **[L: HKB2021pre sec. 2.6]**. So "no HRF in my family
closed the gap" is weaker than "HRF choice does not explain the gap", and I only
claim the former. Fitting the HRF per subject is the obvious next experiment and
is not done here.

## Experiment 06 — across subjects and hemispheres

Three subjects, both hemispheres, run count fixed at 4 in every condition
**[C: experiments/06_multisubject.py — `--n_runs`, applied as `run_paths[:n_runs]`]**:

| subject | hemi | vertices | r_ecc | r_sigma | gap |
|---|---|---|---|---|---|
| sub-wlsubj001 | L | 2791 | 0.986 | 0.724 | 0.262 |
| sub-wlsubj001 | R | 3113 | 0.976 | 0.795 | 0.181 |
| sub-wlsubj004 | L | 2148 | 0.851 | 0.459 | 0.392 |
| sub-wlsubj004 | R | 2334 | 0.967 | 0.493 | 0.474 |
| sub-wlsubj006 | L | 2849 | 0.987 | 0.778 | 0.209 |
| sub-wlsubj006 | R | 2580 | 0.971 | 0.705 | 0.266 |

Each r in the table is a correlation computed **across the V1 vertices within
that hemisphere** — between 2148 and 3113 of them — not across hemispheres
**[M: the `vertices` column, multisubject.json]**. The summaries below are the
mean and standard deviation of those six per-hemisphere correlations
**[C: experiments/06_multisubject.py — `statistics.mean` and `statistics.stdev`
over the rows]**.

r_ecc mean 0.956, sd 0.052, range 0.851–0.987; r_sigma mean 0.659, sd 0.146,
range 0.459–0.795; gap mean 0.297, sd 0.113, range 0.181–0.474
**[M: multisubject.json]**. r_ecc exceeded r_sigma in
6 of 6 hemispheres **[M: same file]**. The ratio of the two standard deviations is
2.8 **[M: 0.146 / 0.052, arithmetic]**. sub-wlsubj004 has the lowest r_ecc of the
three subjects, 0.851 and 0.967, and the two largest gaps, 0.392 and 0.474
**[M: same file]**.

## Experiment 07 — fitting the HRF, as the reference does

Experiment 05 could only sweep fixed HRFs. This one mirrors the reference
procedure directly **[L: HKB2021pre sec. 2.6]**: fit pRF parameters with the
canonical HRF, hold them fixed and fit five HRF parameters on the 500
best-fitting vertices, then hold the fitted HRF fixed and refit the pRF
parameters **[C: experiments/07_fit_hrf.py — `hrf5`, `sse_for_hrf`, the three
stages in `main`]**. The neural response does not depend on the HRF, so it is
computed once per vertex and each HRF evaluation is a convolution plus a linear
fit **[C: same file — `neural_for` is called once, outside the optimiser]**.

| | r_ecc | r_sigma | gap | median sigma |
|---|---|---|---|---|
| left, canonical HRF | 0.995 | 0.761 | 0.235 | 0.95 |
| left, fitted HRF | 0.994 | 0.731 | 0.263 | 0.92 |
| right, canonical HRF | 0.995 | 0.893 | 0.101 | 0.93 |
| right, fitted HRF | 0.994 | 0.842 | 0.152 | 0.92 |

**[M: hrf_fit_sub-wlsubj001_L.json, hrf_fit_sub-wlsubj001_R.json]**

Fitting the HRF made agreement with the reference **worse**, by 0.029 in the left
hemisphere and 0.051 in the right **[M: same files, field `delta_r_sigma`]**,
while reducing the residual sum of squares of my own fit from 57810 to 50866 on
the left **[M: printed by the script]**. So the fit improved against my own data
and moved away from the reference.

The diagnostic that explains this: in both hemispheres the fitted undershoot
delay came out at exactly 8.00 s, the lower bound of the permitted range
**[M: same files, field `hrf_fitted`; C: experiments/07_fit_hrf.py — `BOUNDS`]**.
**[I]** A solution that sits on a parameter boundary is not a physiological
estimate; I read it as the optimiser absorbing model misspecification into the
HRF rather than recovering a haemodynamic response. On synthetic data generated
from a known non-canonical HRF the same procedure did recover the shape
(correlation 0.93 with the true HRF, against 0.54 for the canonical one) and
raised sigma recovery from 0.43 to 0.75, so the machinery works when the model
is exactly right and fails when it is not.

**What this settles, and what it does not.** **[I]** The concern raised in
Experiment 05 was that the size gap might be an artifact of holding the HRF
fixed. A direct attempt to fit it did not close the gap; it widened it slightly.
That removes the most obvious version of the worry. **[I]** But it is not a clean
test: my five-parameter fit is not demonstrably the same procedure as the
reference's, and it hit a bound. A matched implementation might still behave
differently, so this rules out my own HRF choice as the explanation without
ruling out HRF specification in general.

---

## What I take from this

**[I]** Neither solution here is ground truth. Everything above is agreement
between two independent implementations fitting the same data; where they
disagree, nothing in this repository says which one is closer to the truth.
"Reference" throughout means the solution I compared against, not the correct
answer.

**[I]** Three things I varied — data quantity, hemisphere, assumed HRF — each
moved size agreement substantially while position agreement stayed close to
constant. **[I]** That pattern is consistent with the mechanism Lage-Castellanos
et al. describe **[L: LC2020]**, but consistency is not demonstration, and the
two are not even the same quantity: they measure reliability within and between
subjects using one pipeline, while I measure agreement between two different
pipelines **[L: LC2020]**. **[I]** So this reproduces the *direction* they
report, not their measurement.

**[I]** Four candidate explanations were tested and none accounted for the gap.
Several remain untested and are the obvious next places to look: parameter
bounds and any regularisation inside the reference fitter, its coarse-to-fine
search against my grid-plus-refine, spatial smoothing applied before its fit but
not mine, and differences in the objective function itself. None of these is
ruled out here.

**[I]** The one documented pipeline difference — the reference fits its HRF and
Experiments 03–06 do not **[L: HKB2021pre sec. 2.6]** — was tested directly in
Experiment 07 and did not account for the gap
**[M: hrf_fit_sub-wlsubj001_L.json]**. **[I]** That closes the obvious objection
without closing the general one, since my HRF fit hit a bound and so is not a
demonstrated match to theirs.

**[I]** I am not claiming a gap value. It ranged from 0.101 to 0.474 across
conditions **[M: runcount_sub-wlsubj001_R.json, multisubject.json]**, so a single
number would describe only the condition it came from.

## Limitations

Three subjects **[M: multisubject.json]**, one dataset — `ds003787` is the
`--dataset` default in each of the four scripts that read real data
**[C: experiments/03_fit_real.py, 04_runcount_experiment.py,
05_hrf_sensitivity.py, 06_multisubject.py; 00 and 01 read no dataset at all]** —
one reference
implementation **[L: ds003787]**, and V1 only: every experiment restricts
to vertices labelled 1 in the shipped ROI file **[C: `np.round(roi) == 1` in
experiments/03_fit_real.py, 04_runcount_experiment.py, 05_hrf_sensitivity.py,
06_multisubject.py]**.

**[I]** Correlation is attenuated by noise in both solutions, and size is the
noisier quantity in both, so some part of the gap is attenuation rather than
disagreement. I have not quantified it. **[I]** The test that would separate them
is split-half reliability computed within each implementation; this repo does not
do that.

On the HRF: the reference fits a 5-parameter HRF per participant
**[L: HKB2021pre sec. 2.6]** and Experiments 03–06 hold a canonical one fixed
**[C: src/prf_model.py — `double_gamma_hrf`]**. Experiment 07 fits one and finds
that doing so does not close the size gap **[M: hrf_fit_sub-wlsubj001_L.json,
hrf_fit_sub-wlsubj001_R.json]**. **[I]** That answers the obvious form of the
objection, but the fitted solution sat on a parameter bound, so I cannot claim my
HRF fitting is equivalent to the reference's, and a matched implementation
remains untested.

## Known issues

On macOS/ARM, numpy raises `divide by zero`, `overflow` and `invalid value`
RuntimeWarnings from `matmul`, including inside `build_prediction_bank` where the
inputs are a binary stimulus array and bounded Gaussians **[M: terminal output on
that machine]**. The same code produced no warnings and the same numerical
results on Linux/aarch64 **[M: terminal output on that machine]**. **[I]** I take
these to be spurious and to originate below numpy rather than in the data; I have
not traced them to a cause.

Vertices whose mean signal is zero or non-finite are excluded from every fit and
correlation rather than zero-filled **[C: `clean_run` in
experiments/04_runcount_experiment.py, 05_hrf_sensitivity.py,
06_multisubject.py]**. An earlier version used `numpy.nan_to_num`, which maps
positive infinity to 1.7976931348623157e+308, the largest representable float64
**[M: `np.nan_to_num(np.array([np.inf]))` returns exactly
`np.finfo(np.float64).max`, checked on numpy 2.2.6]**.
**[I]** That was a bug in my code, not a property of the data, and this is the fix.

---

## Inferences and judgements

Every **[I]** marker in the body appears here, in document order.
`check_readme.py` compares the two counts and fails if this list is shorter.

1. That Experiments 04, 05 and 06 amount to attempts to explain the gap away.
2. That the HRF therefore remains a live alternative explanation for part of it.
3. That the NYU data are 3T — inferred from the paper's 3T-versus-7T contrast
   plus the `ses-nyu3t01` session identifiers, not from an explicit sentence.
4. That the runtime stimulus-versus-BOLD length check is needed because a
   mismatch would rescale the maps rather than raise an error.
5. That the stimulus aperture is constant across runs. Verified only for run 01
   against runs 02 and 03; runs 04–12 were never compared.
6. That describing the reference pipeline is necessary for reading the
   comparisons that follow.
7. That the order of percent-signal-change and run-averaging does not matter
   because both operations are linear. Not verified on these data.
8. That the two pipeline differences are adequately revisited in Experiment 05
   and Limitations.
9. That the sign of the size-versus-eccentricity slope is a valid pass/fail check
   on the pipeline.
10. That under-using the available runs was a plausible way to manufacture the
    size gap and had to be ruled out first.
11. That my earlier "structural gap" description was wrong.
12. That the HRF difference between the pipelines is real and is what makes
    Experiment 05 worth running.
13. Which HRF variants count as physiologically plausible in Experiment 05.
14. That absolute pRF size is not reportable without fixing an HRF.
15. That sweeping one parameter of a fixed HRF is not equivalent to fitting five,
    so only the weaker claim is made.
16. That the three perturbations moved size agreement while leaving position
    agreement roughly constant, described as one pattern.
17. That this pattern is consistent with the mechanism of Lage-Castellanos et al.
    (2020) without demonstrating a shared cause.
18. That some unknown share of the residual gap belongs to the unmatched HRF
    fitting rather than to model geometry.
19. That no single gap value should be quoted.
20. That part of the gap is correlation attenuation rather than disagreement.
21. That split-half reliability within each implementation would separate them.
22. That Experiment 05 cannot exclude HRF fitting, stated again as the primary
    limitation.
23. That the macOS-only `matmul` warnings are spurious and originate below numpy.
24. That the `nan_to_num` behaviour was a bug in my code rather than a property
    of the data.
25. That reporting the timings to one or two significant figures, and treating
    the structural argument as the durable one, is the honest way to present a
    measurement that varies by tens of percent between runs.
26. That the size-versus-position sensitivity ratio deserves only two
    significant figures, because it divides by a range of about 0.01 and so
    moves between 11.6 and 12.0 depending on how the inputs are rounded.
27. That a fitted HRF sitting on a parameter boundary is absorbing model
    misspecification rather than recovering a haemodynamic response.
28. That Experiment 07 removes the obvious form of the HRF objection.
29. That it does not remove the general form, because my five-parameter fit is
    not a demonstrated match to the reference's procedure.
30. That Experiment 07 answers the objection well enough to state in
    Limitations, while leaving a matched implementation untested.
31. That neither solution is ground truth, so "reference" should be read as
    "what I compared against" rather than "the correct answer".
32. That this work reproduces the direction Lage-Castellanos et al. report but
    not their measurement, since reliability within one pipeline and agreement
    between two pipelines are different quantities.
33. Which untested factors are the plausible next candidates for the residual
    gap. That list is my judgement about where to look, not a set of results.

## Layout

```
README.md                             this file
SETUP.md                              how to download the data and rerun everything
check_readme.py                       verifies the source tags in this README resolve
audit_numbers.py                      recomputes every number quoted in the prose
requirements.txt                      numpy, scipy, matplotlib, nibabel
LICENSE                               MIT
CITATION.cff                          citation metadata, also read by Zenodo
.gitignore                            excludes the downloaded dataset and .venv

src/prf_model.py                      forward model, HRF, per-vertex grid + refine
src/prf_fast.py                       prediction-bank fitter used for all real data

experiments/00_benchmark_fitter.py    timings behind the speed figures
experiments/01_synthetic_recovery.py  ground-truth recovery, needs no download
experiments/03_fit_real.py            one fit, benchmarked against vistasoft
experiments/04_runcount_experiment.py data-quantity control
experiments/05_hrf_sensitivity.py     HRF control
experiments/06_multisubject.py        across subjects and hemispheres
experiments/07_fit_hrf.py             fits the HRF, as the reference does
experiments/inspect_dataset.py        dumps a BIDS dataset's real structure

results/                              one JSON and one figure per experiment
```

There is no `experiments/02`. The numbering follows the order the work was done
in, and step 02 was a planning document that the finished scripts replaced.

## Running it

```bash
pip install -r requirements.txt
python experiments/00_benchmark_fitter.py
python experiments/01_synthetic_recovery.py
```

Neither needs a download **[C: both scripts construct their own stimulus]**. For
the rest see `SETUP.md`. Each fsnative BOLD run is 117 MB **[M: `ls -lh` on the
downloaded files]**, so 12 runs of one hemisphere is about 1.4 GB and both
hemispheres about 2.8 GB **[M: arithmetic]**.

## References

- Dumoulin, S.O. & Wandell, B.A. (2008). Population receptive field estimates in
  human visual cortex. *NeuroImage* 39(2), 647–660.
  [DOI 10.1016/j.neuroimage.2007.09.034](https://doi.org/10.1016/j.neuroimage.2007.09.034)
- Lage-Castellanos, A., Valente, G., Senden, M. & De Martino, F. (2020).
  Investigating the reliability of population receptive field size estimates
  using fMRI. *Frontiers in Neuroscience* 14, 825.
  [DOI 10.3389/fnins.2020.00825](https://doi.org/10.3389/fnins.2020.00825)
- Himmelberg, M.M., Kurzawski, J.W., Benson, N.C., Pelli, D.G., Carrasco, M. &
  Winawer, J. (2021). Cross-dataset reproducibility of human retinotopic maps.
  *NeuroImage* 244, article 118609.
  [DOI 10.1016/j.neuroimage.2021.118609](https://doi.org/10.1016/j.neuroimage.2021.118609).
  Every passage and section number cited above was read in the version 4 preprint,
  [DOI 10.1101/2021.04.12.439348](https://doi.org/10.1101/2021.04.12.439348),
  not in the published article.
- NYU Retinotopy Dataset, OpenNeuro `ds003787`, CC0.
  [DOI 10.18112/openneuro.ds003787.v1.0.1](https://doi.org/10.18112/openneuro.ds003787.v1.0.1)
- vistasoft / mrVista, as distributed with `ds003787` under
  `derivatives/prfanalyze-vista` **[L: ds003787]**, run via the
  `prf-analyze-vista` Docker container of Lerma-Usabiaga et al. (2020)
  **[L: HKB2021pre sec. 2.6]**.
