# Getting the data and reproducing the results

Experiments 00 and 01 need no data. Everything else reads the NYU Retinotopy
dataset, OpenNeuro `ds003787`, which is CC0 and must be downloaded separately —
it is not in this repository.

## Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt openneuro-py
```

Run the two experiments that need no download, to confirm the environment works:

```bash
python experiments/00_benchmark_fitter.py
python experiments/01_synthetic_recovery.py
```

`01` should print recovery correlations near x0 = 0.996, y0 = 0.995,
eccentricity = 0.978, sigma = 0.848; the seed is fixed, so these are exact on a
given platform.

## Notes on `openneuro-py` that cost me time

These are behaviours of `openneuro-py` 2023.1.0 that are not obvious:

- The flag is `--target_dir`, with an underscore. `--target-dir` is rejected.
- `--include` does **not** accept wildcards. `"README*"` fails; `"README"` works.
  Paths must be exact files, or directories.
- If any single `--include` path does not exist, the whole call aborts and
  downloads nothing. Batch cautiously.
- Every call re-traverses the dataset index first, which takes about two minutes
  regardless of how little you are downloading. Put several `--include` flags in
  one call rather than looping.
- A failed path prints "Perhaps you mean one of these paths", which is a usable
  way to discover the real filenames.

## Download

Small metadata and derivatives first:

```bash
openneuro-py download --dataset ds003787 \
  --include "dataset_description.json" \
  --include "participants.tsv" \
  --include "README" \
  --target_dir ds003787

openneuro-py download --dataset ds003787 \
  --include "derivatives/stimulus_apertures" \
  --target_dir ds003787
```

Then, per subject, the ROIs and the reference pRF solutions (both small):

```bash
for S in sub-wlsubj001 sub-wlsubj004 sub-wlsubj006; do
  openneuro-py download --dataset ds003787 \
    --include "derivatives/ROIs/$S" \
    --include "derivatives/prfanalyze-vista/$S" \
    --target_dir ds003787
done
```

Then the surface time-series. Each file is 117 MB, so decide how many you want
before starting. Four runs per hemisphere is enough to reproduce Experiment 06;
twelve are needed for the full Experiment 04 sweep.

```bash
S=sub-wlsubj001
for H in L R; do
  A=()
  for R in 01 02 03 04; do
    A+=(--include "derivatives/fmriprep/$S/ses-nyu3t01/func/${S}_ses-nyu3t01_task-prf_acq-PA_run-${R}_space-fsnative_hemi-${H}.func.mgz")
  done
  openneuro-py download --dataset ds003787 $A --target_dir ds003787 || echo "FAILED: $S hemi-$H"
done
```

Known gap in the dataset: `run-03` for `sub-wlsubj001` hemi-R does not exist.
Including it will abort the whole call. The right hemisphere of that subject has
11 usable runs, not 12.

To inspect any BIDS dataset's real structure rather than assuming it:

```bash
python experiments/inspect_dataset.py ds003787
```

## Reproduce the experiments

```bash
python experiments/03_fit_real.py --dataset ds003787
python experiments/04_runcount_experiment.py --dataset ds003787
python experiments/04_runcount_experiment.py --dataset ds003787 --hemi R
python experiments/05_hrf_sensitivity.py --dataset ds003787
python experiments/06_multisubject.py --dataset ds003787 --n_runs 4
```

Each writes a JSON file and a figure to `results/`. Experiments 03, 04 and 05
use however many runs are present on disk; 06 takes a fixed count so that data
quantity is held constant across subjects and hemispheres.

## Verifying the README

Every claim in `README.md` carries a tag naming its source. To check that those
tags actually resolve — that each named results file exists, each named function
is in the file it is attributed to, and no paragraph is untagged:

```bash
python check_readme.py
```

It exits non-zero if anything fails. If it reports missing files under
`results/`, the corresponding experiment has not been run on this machine yet.

`check_readme.py` only confirms that the tags point somewhere real. To check the
numbers themselves, recomputing each figure quoted in the prose from the JSON
files and comparing:

```bash
python audit_numbers.py
```

This one found a genuine error during development: a ratio had been computed
from values already rounded to three decimals, giving 11.6 where the unrounded
data give 12.0.
