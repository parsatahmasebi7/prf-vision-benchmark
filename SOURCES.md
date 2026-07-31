# Sources

Every `[L: ...]` tag in the README refers to one of the keys below. `check_readme.py`
enforces that: a tag naming a key that is not listed here is an error, and so is a
key listed here that no tag uses.

Each entry records **what I actually read**, not merely what exists. Where I read a
preprint rather than the published article, that is stated, because section numbers
differ between the two.

---

## `DW2008`

Dumoulin, S.O. & Wandell, B.A. (2008). Population receptive field estimates in
human visual cortex. *NeuroImage* 39(2), 647–660.
DOI [10.1016/j.neuroimage.2007.09.034](https://doi.org/10.1016/j.neuroimage.2007.09.034)

**Read:** abstract and citation metadata, retrieved via PubMed (PMID 17977024).
**Not read:** the full text.

**Used in the README for:** that this paper introduced the pRF method, computing a
model from responses to a wide range of stimuli, and reported quantitative pRF size
estimates in medial, lateral and ventral occipital regions. All of that is stated
in the abstract.

**Not claimed from this source:** that pRF size increases with eccentricity. The
abstract does not state it in those terms, so that claim is attributed to
`HKB2021pre` instead, which does.

---

## `LC2020`

Lage-Castellanos, A., Valente, G., Senden, M. & De Martino, F. (2020).
Investigating the reliability of population receptive field size estimates using
fMRI. *Frontiers in Neuroscience* 14, 825.
DOI [10.3389/fnins.2020.00825](https://doi.org/10.3389/fnins.2020.00825)

**Read:** full abstract, retrieved via PubMed (PMID 32848580).
**Not read:** the full text.

**Used in the README for:** that the estimate of the pRF mean has been proven
highly reliable while the estimate of pRF size has been shown not to be consistent
within or between subjects; and that this follows from an inherent property of the
Gaussian pRF model, namely that goodness of fit is less sensitive to variations in
pRF size than to variations in the pRF mean. Both are stated in the abstract, close
to verbatim.

**Not claimed from this source:** that my own measurements share a cause with the
mechanism they describe. That is flagged as an inference in the README.

---

## `HKB2021`

Himmelberg, M.M., Kurzawski, J.W., Benson, N.C., Pelli, D.G., Carrasco, M. &
Winawer, J. (2021). Cross-dataset reproducibility of human retinotopic maps.
*NeuroImage* 244, article 118609.
DOI [10.1016/j.neuroimage.2021.118609](https://doi.org/10.1016/j.neuroimage.2021.118609)

**Read:** nothing. This is the published version of record, cited so that readers
reach the canonical article. Its DOI, volume and article number were verified
against the full citation as indexed.

**Everything substantive is cited from `HKB2021pre` below.** Section numbers in this
README do **not** refer to this version.

---

## `HKB2021pre`

Himmelberg, M.M., Kurzawski, J.W., Benson, N.C., Pelli, D.G., Carrasco, M. &
Winawer, J. (2021). Cross-dataset reproducibility of human retinotopic maps.
bioRxiv, version 4.
DOI [10.1101/2021.04.12.439348](https://doi.org/10.1101/2021.04.12.439348)

**Read:** the full text of the MRI acquisition section, section 2.3 (pRF
stimulus), section 2.5 (fMRIPrep preprocessing), section 2.6 (pRF model) and
section 2.6.1 (individual-participant fits), and the results text on
between-dataset correlations. All section numbers cited in the README are from this
version.

**Tag forms used in the README:** `[L: HKB2021pre]`,
`[L: HKB2021pre sec. 2.3]`, `[L: HKB2021pre sec. 2.6]`,
`[L: HKB2021pre sec. 2.6.1]`, `[L: HKB2021pre, MRI acquisition section]`,
`[L: HKB2021pre, results text]`.

**Used in the README for:**

- Stimulus geometry: circular aperture of 12.4° radius; bar aperture 3.1° wide,
  one eighth of the 24.8° full extent; 24 equal steps per sweep, one per second,
  synchronised to MR acquisition at TR 1 s; 8 sweep directions. (sec. 2.3)
- Between 4 and 12 functional EPI runs per participant. (MRI acquisition section)
- That the two datasets compared differ in field strength, 3T versus 7T.
- That time-series across all preprocessed scans with the same stimulus were
  averaged per participant, then converted to BOLD percent signal change before
  fitting. (sec. 2.6.1)
- That the reference pRF is a circular 2D Gaussian in `x`, `y`, `σ`, multiplied
  pointwise by the stimulus aperture and convolved with an HRF, following DW2008.
  (sec. 2.6)
- That the HRF is parameterised by 5 values describing a difference of two gamma
  functions, is **fitted rather than fixed**, and is held constant across vertices
  within a participant but differs between participants. (sec. 2.6)
- The multi-stage coarse-to-fine fitting procedure, including the stage in which
  pRF parameters are held fixed while the HRF is fitted and the subsequent refit.
  (sec. 2.6)
- That the reference was run via the `prf-analyze-vista` Docker container,
  github.com/vistalab/prfmodel, citing Lerma-Usabiaga et al. (2020). (sec. 2.6)
- That the expected retinotopic organisation includes pRF sizes increasing with
  eccentricity while scaling larger in higher-order areas. (results text)

**Not claimed from this source:** an explicit statement that the NYU data are 3T.
The paper contrasts 3T with 7T; combining that with the `ses-nyu3t01` session
identifiers on disk is my inference and is flagged as such.

---

## `ds003787`

NYU Retinotopy Dataset, OpenNeuro `ds003787`. Licence CC0.
DOI [10.18112/openneuro.ds003787.v1.0.1](https://doi.org/10.18112/openneuro.ds003787.v1.0.1)

**Read:** `dataset_description.json`, `participants.tsv` and `README`, all
downloaded with the dataset and read in full.

**Used in the README for:**

- The licence and DOI, both from `dataset_description.json`.
- That `derivatives/prfanalyze-vista` holds the vistasoft pRF output per subject on
  the fsnative surface as `eccen.mgz`, `sigma.mgz`, `angle.mgz`, `angle_adj.mgz`,
  `vexpl.mgz`, `x.mgz` and `y.mgz`; and that `derivatives/ROIs` holds V1, V2, V3
  and hV4 ROIs on the fsnative surface. Both from the dataset README.
- That the dataset also contains raw and fMRIPrep-preprocessed functional data on
  the fsnative and fsaverage surfaces, FreeSurfer output and Bayesian-inferred
  retinotopic maps. From the dataset README.

**Not found in either file:** the number of runs used to compute the reference
vistasoft solutions, or its HRF parameters. Both are stated as unknown in the
README's Limitations, and the run count is instead taken from `HKB2021pre`
sec. 2.6.1, which says all same-stimulus scans were averaged.

---

## `zenodo21726011`

This repository's own Zenodo archive.
Concept DOI [10.5281/zenodo.21726011](https://doi.org/10.5281/zenodo.21726011);
version v1.0.0 has DOI 10.5281/zenodo.21726012.

**Read:** the Zenodo record page for this deposit.

**Used in the README for:** the statement that the concept DOI represents all
versions and always resolves to the latest one. Zenodo states this on the record
page under Versions: "This DOI represents all versions, and will always resolve
to the latest one."

---

## `vistasoft`

vistasoft / mrVista, Vista Lab, Stanford University, as distributed with
`ds003787` under `derivatives/prfanalyze-vista`.

**Read:** nothing of the source code. The reference solutions are used as shipped
data files; their provenance is documented in `HKB2021pre` sec. 2.6 and in the
`ds003787` README.

**Used in the README for:** naming what the comparison is against. No claim is made
about vistasoft's internals beyond what `HKB2021pre` states.
