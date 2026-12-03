# Test an untargeted LC–MS pipeline

Use a known mixture to check feature detection, alignment, ion grouping and quantification. The [worked notebook](https://github.com/glasgowcompbio/vimms/blob/main/demo/untargeted/benchmark.ipynb) follows three examples from raw spectra to a real XCMS/CAMERA result. From a source checkout, install the notebook dependencies with `poetry install --with dev`, then open the notebook and run all cells.

```sh
poetry run jupyter lab demo/untargeted/benchmark.ipynb
```

After installation the notebook runs offline with Python. It generates temporary local files and scores the shipped export.

## Generate the inputs

Run from the repository root with the ViMMS Python environment active.

```sh
python -m demo.untargeted.generate experiment --seed 42
```

Choose a new output directory. Give your pipeline only `experiment/inputs/`. It contains six centroided positive-mode mzML acquisitions with MS1 and Top-1 DDA MS2 scans, and `samples.csv` with sample ID, relative filename, condition and injection order. There are three cases and three controls. Seed 42 reproduces the shipped example. A different seed changes sample order, retention times and abundances and requires a new pipeline export.

Hold back `experiment/truth/` until evaluation. Twelve synthetic analytes include three twofold increases, two twofold decreases, six unchanged abundances and one case-specific absence. C03 and C06 co-elute. Formulas set the masses and natural isotope envelopes. The panel uses singly charged protonated and sodium ions. Underlying abundance ratios are fixed by design. Small per-injection variation and discrete MS1 sampling affect measured ratios.

## Export and score measured features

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
python -m demo.untargeted.score experiment/truth demo/untargeted/reference/features.csv report
```

To evaluate your own pipeline, substitute the path to its CSV for `demo/untargeted/reference/features.csv`. By default the scorer allows 10 ppm mass error and 3 seconds of retention-time error. Set `--ppm` and `--rt-seconds` to change these tolerances.

- **Detection.** The scorer maximises the number of one-to-one matches inside both tolerances and then minimises their combined scaled distance. It scores detections against observable ions. It separately checks excess detections at the expected mass and time of designed absences. Those still count as extras.
- **Alignment and ion grouping.** Among matched observations, alignment compares pairs across injections sharing an ion or aligned feature ID. Ion grouping compares pairs within each injection sharing a compound or reported group. A split loses a true pair and a merge introduces a false pair. Blank group IDs give no predicted links. An undefined precision or recall is recorded as null.
- **Quantification.** For each compound, use the protonated monoisotope and divide median detected case area by median detected control area. Read the replicate counts alongside the ratio. A missing median or zero denominator leaves the ratio undefined. The log2 error compares positive measured and designed ratios.
- **Outputs.** `summary.json` summarises performance, `matches.csv` exposes coordinates, areas, IDs and disposition for individual observations, and `quantification.csv` gives group medians and fold changes. Truth areas are trapezoidal integrals of the sampled MS1 traces in intensity-seconds. Isotope components with the same nominal label have distinct ion IDs. This fixture scores emitted fine structure, including weak peaks a pipeline may intentionally filter.

## Regenerate the XCMS/CAMERA reference

The example used R 4.3.3, XCMS 4.0.0 and CAMERA 1.58.0. The script runs centWave, aligns across samples using density grouping, and groups related ions with CAMERA. It exports original apex times and integrated areas for measured peaks. The script records package versions using `sessionInfo()`.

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

With the supplied settings the export contains 474 matched observations, 288 missed ions, and no extras. On the matches, ion-grouping precision is 0.853 and recall is 0.530. These numbers describe this panel and processing configuration.
