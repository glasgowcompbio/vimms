# Test an untargeted LC–MS pipeline

| Question | Experiment | Requirements |
| --- | --- | --- |
| Can my pipeline detect, align, group and quantify known ions? | [Six-injection benchmark](#six-injection-benchmark) | Python. The notebook generates the mzML files and scores the bundled XCMS/CAMERA export offline. |
| If I can follow up ten precursors, does grouping ions help me select more distinct changing compounds? | [Public-data shortlist study](#public-data-shortlist-study) | Python, Docker and public LC–MS acquisitions. A full run takes several hours. |

## Six-injection benchmark

From the repository root, run the following commands and choose **Run All**. The executed notebook shows the chromatograms, recovery of weak isotopes, grouping of co-eluting compounds and case/control area ratios. [Benchmark notebook](https://github.com/glasgowcompbio/vimms/blob/30771a1a75dfc3798a20d4c1031e87077bc14aa3/demo/untargeted/benchmark.ipynb)

```sh
poetry install --with dev
poetry run jupyter lab demo/untargeted/benchmark.ipynb
```

### Generate the inputs

Run from the repository root with the ViMMS Python environment active.

```sh
python -m demo.untargeted.benchmark generate experiment --seed 42
```

Choose a new output directory. Give your pipeline only `experiment/inputs/`. It contains six centroided positive-mode mzML acquisitions with MS1 and Top-1 DDA MS2 scans, and `samples.csv` with sample ID, relative filename, condition and injection order. There are three cases and three controls. Seed 42 reproduces the shipped example. A different seed changes sample order, retention times and abundances and requires a new pipeline export.

Hold back `experiment/truth/` until evaluation. Twelve synthetic analytes include three twofold increases, two twofold decreases, six unchanged abundances and one case-specific absence. C03 and C06 co-elute. Formulas set the masses and natural isotope envelopes. The panel uses singly charged protonated and sodium ions. Underlying abundance ratios are fixed by design. Small per-injection variation and discrete MS1 sampling affect measured ratios.

### Export and score measured features

Export one row per detected feature per injection. The shipped example is `demo/untargeted/reference/features.csv`.

| CSV column | Meaning |
| --- | --- |
| `sample_id` | Exact ID in the sample sheet |
| `feature_id` | Aligned ion-feature ID shared across injections |
| `mz` | Measured ion m/z in that injection |
| `rt_seconds` | Observed apex in original acquisition seconds. Convert minutes before export. |
| `area` | Finite, nonnegative integrated peak area in consistent units |
| `compound_group_id` | Optional predicted group of related ions. Omit this column to leave grouping unscored. |

Omit undetected observations and imputed or gap-filled values for this detection benchmark. Within a sample each feature ID must be unique. Use the sample-specific acquisition time even if your pipeline also calculates a corrected alignment time.

```sh
python -m demo.untargeted.benchmark score experiment/truth demo/untargeted/reference/features.csv report
```

To evaluate your own pipeline, substitute the path to its CSV for `demo/untargeted/reference/features.csv`. By default the scorer allows 10 ppm mass error and 3 seconds of retention-time error. Set `--ppm` and `--rt-seconds` to change these tolerances.

- **Detection.** The scorer maximises the number of one-to-one matches inside both tolerances and then minimises their combined scaled distance. It scores detections against observable ions. It separately checks excess detections at the expected mass and time of designed absences. Those still count as extras.
- **Alignment and ion grouping.** Among matched observations, alignment compares pairs across injections sharing an ion or aligned feature ID. Ion grouping compares pairs within each injection sharing a compound or reported group. A split loses a true pair and a merge introduces a false pair. Blank group IDs give no predicted links. An undefined precision or recall is recorded as null.
- **Quantification.** For each compound, use the protonated monoisotope and divide median detected case area by median detected control area. Read the replicate counts alongside the ratio. A missing median or zero denominator leaves the ratio undefined. The log2 error compares positive measured and designed ratios.
- **Outputs.** `summary.json` summarises performance, `matches.csv` exposes coordinates, areas, IDs and disposition for individual observations, and `quantification.csv` gives group medians and fold changes. Truth areas are trapezoidal integrals of the sampled MS1 traces in intensity-seconds. Isotope components with the same nominal label have distinct ion IDs. This fixture scores emitted fine structure, including weak peaks a pipeline may intentionally filter.

### Regenerate the XCMS/CAMERA reference

The example used R 4.3.3, XCMS 4.0.0 and CAMERA 1.58.0. The script detects chromatographic peaks with centWave and aligns them across samples by density grouping. CAMERA uses across-sample abundance correlation and isotope evidence to group co-eluting ions. The export contains original apex times and integrated areas for measured peaks. The script records package versions using `sessionInfo()`.

```sh
Rscript demo/untargeted/reference/xcms_camera.R experiment/inputs features.csv
```

To reproduce the pinned Linux environment with Docker, run from the repository root after generating seed 42. The container receives the public inputs and the R script through read-only mounts. The output directory must be writable.

```sh
mkdir -p reference-output
docker run --rm --network none -e OPENBLAS_NUM_THREADS=1 \
  -v "$PWD/experiment/inputs:/inputs:ro" \
  -v "$PWD/demo/untargeted/reference/xcms_camera.R:/run_reference.R:ro" \
  -v "$PWD/reference-output:/output" \
  quay.io/biocontainers/bioconductor-camera@sha256:5c7178776233646d8f45895f0c31f13d3046deaa7c7bdc61fd5aa71e0ed968e2 \
  Rscript /run_reference.R /inputs /output/features.csv
```

## Public-data shortlist study

We compare three ways to select ten precursors for MS/MS. We rank individual XCMS features or select one feature per CAMERA group using either peak-shape or abundance correlations. Each shortlist is scored by the number of distinct changing compounds it represents. The executed notebook contains the digital spike counts, the physical apple marker ranks and a measured chromatogram alongside its ViMMS reconstruction. [Study notebook](https://github.com/glasgowcompbio/vimms/blob/30771a1a75dfc3798a20d4c1031e87077bc14aa3/demo/untargeted/hybrid_shortlist.ipynb)

### One physical injection, three digital acquisitions

| Acquisition | What supplies the MS1 signal |
| --- | --- |
| Measured | Recorded control centroids plus known digital spikes |
| Reconstructed | The complete set of fitted ions, the signal left in the same recording after fitting, and the same spikes |
| Peaks only | The same fitted ions and spikes on the original scan schedule |

ViMMS evaluates each added chemical at the recorded times in the recorded scan windows. The input signal already includes instrument noise. Unresolved additions are combined using intensity-weighted mass. Designed compounds are added digitally, so this experiment does not measure ion suppression from physically adding material to the vial.

A control donor supplies two acquisitions, one for each condition. A cohort uses one twelve-compound panel. Six parents change. The final donor is held out of the empirical width and intensity calibration. The seeded run order, parent abundances, shifts, adduct ratios and spike truth are shared by the three arms of each technical replicate. Cropping a window recalibrates and places the panel within that window.

### Run from raw data

Use Python 3.11 or 3.12 and start Docker. From the repository root, open the study notebook in the project environment.

```bash
poetry install --with dev -E mzxml
poetry run jupyter lab demo/untargeted/hybrid_shortlist.ipynb
```

Select **Run All** to fetch the public data, run the reference experiment, check the target assignments and draw the figures. Allow several hours. Each run reuses verified inputs in `study/raw/` and writes its acquisitions, logs and report tables to a new directory under `study/runs/`. To redraw the figures from a completed run, set `existing_report` in the first code cell to its `report/` directory.

You can also run the same experiment from the command line. The example below writes to `study/results/`. Choose a fresh output directory each time.

```bash
poetry install -E mzxml
poetry run python -m demo.untargeted.hybrid_study run --preset reference \
    --data-dir ./study/raw --output-dir ./study/results --fetch
```

1. **Download.** The runner uses the input manifest to fetch six unspiked dialysate injections, 40 apple acquisitions, two authentic apple standard mixtures and the published apple marker table into `study/raw/`. For dialysate it retrieves just the six members needed from the Zenodo archive. A matching SHA-256 checksum lets the runner reuse a cached file. Omit `--fetch` to require a complete, verified local copy. [Input manifest](https://github.com/glasgowcompbio/vimms/blob/30771a1a75dfc3798a20d4c1031e87077bc14aa3/demo/untargeted/reference/hybrid_inputs.csv) · [Dialysate data](https://doi.org/10.5281/zenodo.17228661) · [Apple data](https://www.ebi.ac.uk/metabolights/MTBLS59) · [Published apple markers](https://github.com/cran/BioMark/blob/master/data/SpikePos.RData)
2. **Prepare the donor peaks.** The runner calls XCMS centWave in the pinned Docker image for each of the six dialysate and ten apple control injections. It writes one CSV of peak boundaries and a processing log per donor to `study/results/bounds/`. ViMMS uses the boundaries to fit signals from each donor's original scans. [XCMS preparation script](https://github.com/glasgowcompbio/vimms/blob/30771a1a75dfc3798a20d4c1031e87077bc14aa3/demo/untargeted/reference/hybrid_xcms.R)
3. **Run and score.** The runner creates the digital acquisitions, ranks features, scores the ten selected targets, checks replay on a held-out injection and processes the physical apple contrasts. Open `study/results/report/comparison.csv` for the counts or `study/results/report/slots.csv.gz` to inspect each selection. Each synthetic cohort also contains its design, sample sheet, panel and spike truth in `design.json`, `design_samples.csv`, `panel.csv` and `truth.csv.gz`. [Experiment runner](https://github.com/glasgowcompbio/vimms/blob/30771a1a75dfc3798a20d4c1031e87077bc14aa3/demo/untargeted/hybrid_study.py)

### Detector settings

| Matrix | Mass tolerance | Peak widths | Prefilter | Noise floor |
| --- | ---: | --- | --- | ---: |
| Dialysate | 5 ppm | 3–30 s | 3 scans at 1,000 counts | 100 |
| Apple | 20 ppm | 3–25 s | 3 scans at 10 counts | 1 |

Both XCMS centWave profiles use a signal-to-noise threshold of 5. Density grouping uses a 3 s bandwidth and requires detections in at least 40% of one condition and at least two samples. OBI-Warp uses 0.6 m/z bins on the full dialysate gradient and real apple contrasts, and 0.5 m/z bins on the cropped simulations. Counts inside the original picking bounds include the retained background in both the measured and reconstructed spectra. Width is measured above the line between the two endpoints.

### Ranking and interpretation

XCMS detects and aligns features from acquisitions labelled by condition. CAMERA groups candidates by elution time, then calculates within-injection peak-shape or across-injection abundance correlations. The same ranking rule is applied to individual features and each group's highest-ranked representative. Features must be detected in at least half of either arm. They are ranked by absolute log₂ median area ratio using half the tenth percentile of positive observed areas as the additive floor, then by abundance and feature ID to break ties.

To score a selected feature, we take each positive detection that contributed an integrated area and recover that peak’s measured *m/z* and apex time **before alignment**. We compare it with the simulated ions in that same injection, within 5 ppm for dialysate or 20 ppm for apple and within four seconds. A feature earns credit if at least one detection matches, every match points to the same changing parent and no match is flagged as ambiguous. A simulated ion is flagged if another parent overlaps in mass and time or if the measured background reaches 10% of its apex intensity within three seconds. An unmatched detection supplies no evidence. Each changing parent counts once among the ten targets.

For the sensitivity analysis we keep the same ten targets and pool the simulated ion lists across injections. This allows a peak to match an ion or encounter an interference flag from another injection. For the physical apple contrasts, we compare the original detected peak coordinates with published marker ions verified in separate authentic standard mixtures. We score intact-ion evidence and the expanded set of associated marker ions separately. All three contrasts share the same ten controls.

The four simulation designs are the full dialysate gradient, the 560–640 s dialysate interval, and two 385–470 s apple designs. The seed-101 apple design also attempts OBI-Warp on all three arms and scores all three on recorded retention times. The seed-102 apple design places C03 and C06 at the same nominal apex, halves C06 in cases and fixes the adduct ratio.

The earlier study reported aggregate counts. Its original spike draws and per-target assignments were unavailable for verification. [Archived counts](https://github.com/glasgowcompbio/vimms/blob/07874294ae925a86f116f5412ff56aa9719042f3/demo/untargeted/reference/earlier_shortlists.csv)
