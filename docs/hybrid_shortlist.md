# Does grouping ions improve a ten-target follow-up shortlist?

Multiple detected ions can come from one changing compound. With ten MS/MS follow-up slots, a lab can spend several slots on the same compound. The study asks how many distinct changing parents are represented among the ten selected ions, and whether a simulated matrix predicts the gain or loss from grouping.

With digital spikes added to the measured spectra, selecting one target per chromatographic shape group reduced recovery from four changing compounds to three on the full dialysate gradient, increased it from four to five in the seed-101 apple window, and left it unchanged in the crowded dialysate and apple coelution designs. The reconstruction with residual signal reproduced the measured change in the number of compounds selected under shape grouping in 4 of 4 designs and under abundance grouping in 3 of 4. [Counts and ranks](#results-from-the-recreated-study)

## One physical injection, three digital acquisitions

| Acquisition | What supplies the MS1 signal |
| --- | --- |
| Measured | Recorded control centroids plus known digital spikes |
| Reconstructed | The complete set of fitted ions, the signal left in the same recording after fitting, and the same spikes |
| Peaks only | The same fitted ions and spikes on the original scan schedule |

ViMMS evaluates each added chemical at the recorded times in the recorded scan windows. The input signal already includes instrument noise. Unresolved additions are combined using intensity-weighted mass. Designed compounds are added digitally, so this experiment does not measure ion suppression from physically adding material to the vial.

A control donor supplies two acquisitions, one for each condition. A cohort uses one twelve-compound panel. Six parents change. The final donor is held out of the empirical width and intensity calibration. The seeded run order, parent abundances, shifts, adduct ratios and spike truth are shared by the three arms of each technical replicate. Cropping a window recalibrates and places the panel within that window.

## Run from raw data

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

1. **Download.** The runner uses the input manifest to fetch six unspiked dialysate injections, 40 apple acquisitions, two authentic apple standard mixtures and the published apple marker table into `study/raw/`. For dialysate it retrieves just the six members needed from the Zenodo archive. A matching SHA-256 checksum lets the runner reuse a cached file. Omit `--fetch` to require a complete, verified local copy. [Input manifest](https://github.com/glasgowcompbio/vimms/blob/97cde65/demo/untargeted/reference/hybrid_inputs.csv) · [Dialysate data](https://doi.org/10.5281/zenodo.17228661) · [Apple data](https://www.ebi.ac.uk/metabolights/MTBLS59) · [Published apple markers](https://github.com/cran/BioMark/blob/master/data/SpikePos.RData)
2. **Prepare the donor peaks.** The runner calls XCMS centWave in the pinned Docker image for each of the six dialysate and ten apple control injections. It writes one CSV of peak boundaries and a processing log per donor to `study/results/bounds/`. ViMMS uses the boundaries to fit signals from each donor's original scans. [XCMS preparation script](https://github.com/glasgowcompbio/vimms/blob/97cde65/demo/untargeted/reference/hybrid_xcms.R)
3. **Run and score.** The runner creates the digital acquisitions, ranks features, scores the ten selected slots, checks replay on a held-out injection and processes the physical apple contrasts. Open `study/results/report/comparison.csv` for the counts or `study/results/report/slots.csv.gz` to inspect each selection. Each synthetic cohort also contains its design, sample sheet, panel and spike truth in `design.json`, `design_samples.csv`, `panel.csv` and `truth.csv.gz`. [Experiment runner](https://github.com/glasgowcompbio/vimms/blob/97cde65/demo/untargeted/hybrid_study.py)

## Detector settings

| Matrix | Mass tolerance | Peak widths | Prefilter | Noise floor |
| --- | ---: | --- | --- | ---: |
| Dialysate | 5 ppm | 3–30 s | 3 scans at 1,000 counts | 100 |
| Apple | 20 ppm | 3–25 s | 3 scans at 10 counts | 1 |

Both XCMS centWave profiles use a signal-to-noise threshold of 5. Density grouping uses a 3 s bandwidth and requires detections in at least 40% of one condition and at least two samples. OBI-Warp uses 0.6 m/z bins on the full dialysate gradient and real apple contrasts, and 0.5 m/z bins on the cropped simulations. Counts inside the original picking bounds include the retained background in both the measured and reconstructed spectra. Width is measured above the line between the two endpoints.

## Ranking and interpretation

XCMS detects and aligns features from acquisitions labelled by condition. CAMERA groups candidates by elution time, then calculates within-injection peak-shape or across-injection abundance correlations. The same ranking rule is applied to individual features and each group's highest-ranked representative. Features must be detected in at least half of either arm. They are ranked by absolute log₂ median area ratio using half the tenth percentile of positive observed areas as the additive floor, then by abundance and feature ID to break ties.

To score a selected feature, we take each positive detection that contributed an integrated area and recover that peak’s measured *m/z* and apex time **before alignment**. We compare it with the simulated ions in that same injection, within 5 ppm for dialysate or 20 ppm for apple and within four seconds. A feature earns credit if at least one detection matches, every match points to the same changing parent and no match is flagged as ambiguous. A simulated ion is flagged if another parent overlaps in mass and time or if the measured background reaches 10% of its apex intensity within three seconds. An unmatched detection supplies no evidence. Each changing parent counts once among the ten targets.

For the sensitivity analysis we keep the same ten targets and pool the simulated ion lists across injections. This allows a peak to match an ion or encounter an interference flag from another injection. For the physical apple contrasts, we compare the original detected peak coordinates with published marker ions verified in separate authentic standard mixtures. We score intact-ion evidence and the expanded set of associated marker ions separately. All three contrasts share the same ten controls.

The four simulation designs are the full dialysate gradient, the 560–640 s dialysate interval, and two 385–470 s apple designs. The seed-101 apple design also attempts OBI-Warp on all three arms and scores all three on recorded retention times. The seed-102 apple design places C03 and C06 at the same nominal apex, halves C06 in cases and fixes the adduct ratio. This recreation starts from public benchmark commit `3052c69`. The earlier local code, exact spike draws and per-slot reference files were unavailable. Historical counts in `earlier_shortlists.csv` come from the earlier report. New outputs include per-slot evidence, and the notebook compares the counts for which a historical value was reported.

## Results from the recreated study

Each cell gives the number of distinct changing compounds among ten targets using injection-specific evidence, in order of individual-ion ranking, shape grouping and abundance grouping. Six compounds changed in each digital panel. We re-exported XCMS peaks from the saved acquisitions for all 12 digital arms and three physical apple contrasts. The 58,055 feature rows reproduced the saved IDs, feature medians and integrated areas exactly. We reused their CAMERA groups and verified the individual feature rankings against the saved selections. A separate complete CAMERA run on the seed-101 peaks-only apple arm reproduced both sets of group labels for all 52 features.

| Digital cohort | Measured | Reconstructed with residual | Fitted peaks only |
| --- | --- | --- | --- |
| Full dialysate gradient | 4 / 3 / 4 | 4 / 3 / 4 | 4 / 4 / 4 |
| Crowded dialysate window | 4 / 4 / 4 | 4 / 4 / 4 | 4 / 4 / 4 |
| Apple window, seed 101 | 4 / 5 / 5 | 4 / 5 / 4 | 4 / 5 / 5 |
| Apple coelution, seed 102 | 5 / 5 / 5 | 5 / 5 / 5 | 4 / 4 / 5 |

The reconstruction with residual signal reproduced the measured change in the number of compounds selected under shape grouping in 4 of 4 designs and under abundance grouping in 3 of 4. On the full gradient, fitted peaks alone predicted a tie. In the seed-101 apple window, OBI-Warp succeeded on the measured and reconstructed spectra and failed on the sparse peaks-only spectra. All three versions use recorded retention times in that comparison.

The result depends on which injection supplies the evidence for an identification. In the measured apple coelution design, the two highest-ranked shape-group representatives (F00038 and F00008) match C03 and C02 in the injections where XCMS detected them. Pooling spike evidence across injections makes both assignments ambiguous. With the **same ten targets**, injection-specific evidence credits five compounds and pooled evidence credits three. In the seed-101 apple window, pooling changes the measured shape-grouping comparison from a gain (4 to 5) to a tie (3 to 3). The notebook shows both scores for every acquisition.

### What happened in the physical apple experiment?

Six of the nine documented apple compounds had marker ions supported by the authentic standard mixtures. Across all three physical apple contrasts, none of those six compounds appeared among the ten selected targets under any ranking method, using either the intact or expanded marker set. Shape grouping moved the first supported match from rank 45 to 41, 52 to 44, and 98 to 84 in the three contrasts. The table gives the rank of the first supported marker. Both evidence sets gave the same ranks.

| Apple contrast | Individual ions | Shape grouping | Abundance grouping |
| --- | ---: | ---: | ---: |
| 1 | 45 | 41 | 39 |
| 2 | 52 | 44 | 47 |
| 3 | 98 | 84 | 90 |

The physical series uses a different set of compounds from the digital panel. A feature without a match to the standards can still originate from a changing compound.

### How closely did ViMMS reproduce a recorded chromatogram?

The held-out dialysate comparison checked all 2,939 scan times and 3,788,337 centroids from the source mzXML against the written mzML. XCMS picked 25,271 peaks with this protocol, compared with 17,544 previously reported for this injection. ViMMS fitted 12,179 and left ambiguous or unsupported signal in the residual. Across the accepted bounds, the median split-Gaussian reconstruction had 99.3% of measured area, 104.3% of measured height and 98.2% of measured width. The corresponding local-replay medians were 100% for all three.

The executed study notebook contains the matched chromatogram, shortlist comparisons and experimental apple marker ranks. Open it to inspect the saved results. Run it to regenerate the detailed tables locally, including `report/comparison.csv` for the counts and `report/slots.csv.gz` for the individual target assignments.
