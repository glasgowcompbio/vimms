# Does grouping ions improve a ten-target follow-up shortlist?

Multiple detected ions can come from one changing compound. With ten MS/MS follow-up slots, a lab can spend several slots on the same compound. The study asks how many distinct changing parents are represented among the ten selected ions, and whether a simulated matrix predicts the gain or loss from grouping.

Grouping by chromatographic peak shape recovered fewer changing compounds in two of the four digitally spiked cohorts and the same number in the other two when using the recorded background. ViMMS reproduced all four changes in count when it retained the signal left after fitting peaks. In the physical apple experiment, grouping moved the first standard-supported ion up the ranking in all three comparisons, but it still fell outside the ten available slots. [Counts and ranks](#results-from-the-recreated-study)

## One physical injection, three digital acquisitions

| Acquisition | What supplies the MS1 signal |
| --- | --- |
| Measured | Recorded control centroids plus known digital spikes |
| Reconstructed | The complete set of fitted ions, the signal left in the same recording after fitting, and the same spikes |
| Peaks only | The same fitted ions and spikes on the original scan schedule |

ViMMS evaluates each added chemical at the recorded times in the recorded scan windows. The input signal already includes instrument noise. Unresolved additions are combined using intensity-weighted mass. Designed compounds are added digitally, so this experiment does not measure ion suppression from physically adding material to the vial.

A control donor supplies two acquisitions, one for each condition. A cohort uses one twelve-compound panel. Six parents change. The final donor is held out of the empirical width and intensity calibration. The seeded run order, parent abundances, shifts, adduct ratios and spike truth are shared by the three arms of each technical replicate. Cropping a window recalibrates and places the panel within that window.

## Run from raw data

Use Python 3.11 or 3.12 and Poetry. Start Docker, then run the commands below from the repository root. Allow several hours for the reference study and choose a new output directory for each run.

```bash
poetry install -E mzxml
poetry run python -m demo.untargeted.hybrid_study run --preset reference \
    --data-dir ./study/raw --output-dir ./study/results --fetch
```

1. **Download.** The runner uses the input manifest to fetch six unspiked dialysate injections, 40 apple acquisitions, two authentic apple standard mixtures and the published apple marker table into `study/raw/`. For dialysate it retrieves just the six members needed from the Zenodo archive. A matching SHA-256 checksum lets the runner reuse a cached file. Omit `--fetch` to require a complete, verified local copy. [Input manifest](https://github.com/glasgowcompbio/vimms/blob/620e20b/demo/untargeted/reference/hybrid_inputs.csv) · [Dialysate data](https://doi.org/10.5281/zenodo.17228661) · [Apple data](https://www.ebi.ac.uk/metabolights/MTBLS59) · [Published apple markers](https://github.com/cran/BioMark/blob/master/data/SpikePos.RData)
2. **Prepare the donor peaks.** The runner calls XCMS centWave in the pinned Docker image for each of the six dialysate and ten apple control injections. It writes one CSV of peak boundaries and a processing log per donor to `study/results/bounds/`. ViMMS uses the boundaries to fit signals from each donor's original scans. [XCMS preparation script](https://github.com/glasgowcompbio/vimms/blob/620e20b/demo/untargeted/reference/hybrid_xcms.R)
3. **Run and score.** The runner creates the digital acquisitions, ranks features, scores the ten selected slots, checks replay on a held-out injection and processes the physical apple contrasts. Open `study/results/report/comparison.csv` for the counts or `study/results/report/slots.csv.gz` to inspect each selection. Each synthetic cohort also contains its design, sample sheet, panel and spike truth in `design.json`, `design_samples.csv`, `panel.csv` and `truth.csv.gz`. [Experiment runner](https://github.com/glasgowcompbio/vimms/blob/620e20b/demo/untargeted/hybrid_study.py)

## Detector settings

| Matrix | Mass tolerance | Peak widths | Prefilter | Noise floor |
| --- | ---: | --- | --- | ---: |
| Dialysate | 5 ppm | 3–30 s | 3 scans at 1,000 counts | 100 |
| Apple | 20 ppm | 3–25 s | 3 scans at 10 counts | 1 |

Both XCMS centWave profiles use a signal-to-noise threshold of 5. Density grouping uses a 3 s bandwidth and requires detections in at least 40% of one condition and at least two samples. OBI-Warp uses 0.6 m/z bins on the full dialysate gradient and real apple contrasts, and 0.5 m/z bins on the cropped simulations. Counts inside the original picking bounds include the retained background in both the measured and reconstructed spectra. Width is measured above the line between the two endpoints.

## Ranking and interpretation

XCMS detects and aligns features from acquisitions labelled by condition. CAMERA groups candidates by elution time, then calculates within-injection peak-shape or across-injection abundance correlations. The same ranking rule is applied to individual features and each group's highest-ranked representative. Features must be detected in at least half of either arm. They are ranked by absolute log₂ median area ratio using half the tenth percentile of positive observed areas as the additive floor, then by abundance and feature ID to break ties.

For each selected representative, the scorer looks up designed ions within the matrix's mass tolerance and four seconds of the aligned feature. It gives credit when the matches identify one changing parent and all matching observations pass the ambiguity check. That check flags measured background reaching 10% of the designed peak height within three seconds of its apex. Selecting a second ion from the same parent spends another slot and earns no additional credit. Unknown ions from the original matrix can occupy slots. In apple, compare the selected representatives against independently supported published ions, first using intact ions compatible with each standard and then including its published associated ions. The three real contrasts each share the same ten controls. The notebook can be rerun against a new output directory by pointing the environment variable `VIMMS_STUDY_REPORT` at its `report/` subdirectory.

The four simulation designs are the full dialysate gradient, the 560–640 s dialysate interval, and two 385–470 s apple designs. The seed-101 apple design also attempts OBI-Warp on all three arms and scores all three on recorded retention times. The seed-102 apple design places C03 and C06 at the same nominal apex, halves C06 in cases and fixes the adduct ratio. This recreation starts from public benchmark commit `3052c69`. The earlier local code, exact spike draws and per-slot reference files were unavailable. Historical counts in `earlier_shortlists.csv` come from the earlier report. New outputs include per-slot evidence, and the notebook compares the counts for which a historical value was reported.

The optional 120-setting dialysate sweep can reuse the reference run's per-donor bounds. It crosses five seeds, three C06 responses, four C03–C06 spacings and two adduct settings.

```bash
poetry run python -m demo.untargeted.hybrid_grid --data-dir ./study/raw \
    --reference-dir ./study/results --output-dir ./study/grid
```

## Results from the recreated study

Each cell gives the number of distinct changing parents in ten slots, in order of individual-ion ranking, shape grouping and abundance grouping. Six parents changed in each digital panel.

| Digital cohort | Measured | Reconstructed with residual | Fitted peaks only |
| --- | --- | --- | --- |
| Full dialysate gradient | 4 / 3 / 4 | 4 / 3 / 4 | 4 / 4 / 4 |
| Crowded dialysate window | 4 / 4 / 4 | 4 / 4 / 4 | 4 / 4 / 4 |
| Apple window, seed 101 | 3 / 3 / 4 | 3 / 3 / 3 | 4 / 4 / 4 |
| Apple coelution, seed 102 | 5 / 3 / 3 | 5 / 3 / 3 | 4 / 2 / 3 |

The reconstruction with the residual reproduced the change in parent count from shape grouping in all four digital cohorts and from abundance grouping in three. On the full gradient, the measured and reconstructed dialysate matrices each lost one changing parent after shape grouping. Peaks alone predicted a tie for that comparison.

In the crowded dialysate window, the earlier report counted three changing parents from individual ions and five after shape grouping. The recreation recovered four with either method, with identical credited parent assignments by slot in the measured and reconstructed arms. In the seed-101 apple window, only the measured background gained a parent from grouping by abundance. OBI-Warp aligned the measured and reconstructed apple spectra and failed on the sparse peaks-only spectra in that design. All three arms were scored on recorded times.

In the apple coelution design, shape grouping reduced five parents to three on both measured and reconstructed backgrounds. In the measured arm, two C02 ions and a C03 ion shared groups with higher-ranked representatives that had no unique parent match. Once each group supplied only one representative, both parents fell out of the ten slots.

### What happened in the physical apple experiment?

Six of the nine documented apple compounds had supporting ions in the authentic standards. Across the three contrasts, all methods recovered zero of those six compounds in the first ten slots under both evidence rules. Looking further down the ranking shows how close each method came. Each cell below gives the rank of the first standard-supported ion, with 1 as the first available slot. The two evidence rules gave identical ranks. [Apple marker ranks](https://github.com/glasgowcompbio/vimms/blob/620e20b/demo/untargeted/reference/hybrid/apple_marker_ranks.csv)

| Apple contrast | Individual ions | Shape grouping | Abundance grouping |
| --- | ---: | ---: | ---: |
| 1 | 45 | 41 | 39 |
| 2 | 52 | 44 | 47 |
| 3 | 98 | 84 | 90 |

The digitally spiked apple cohorts recovered two to five designed compounds depending on the arm and ranking method. The physical series scored a different set of compounds against the standards. A zero there leaves open whether other selected ions came from changing compounds. The earlier expanded-evidence counts were two, one and one for both individual-ion and shape ranking. The earlier primary evidence and design files would be needed to identify which changes caused these differences.

### How closely did ViMMS reproduce a recorded chromatogram?

The held-out dialysate comparison checked all 2,939 scan times and 3,788,337 centroids from the source mzXML against the written mzML. XCMS picked 25,271 peaks with this protocol, compared with 17,544 previously reported for this injection. ViMMS fitted 12,179 and left ambiguous or unsupported signal in the residual. Across the accepted bounds, the median split-Gaussian reconstruction had 99.3% of measured area, 104.3% of measured height and 98.2% of measured width. The corresponding local-replay medians were 100% for all three.

The worked notebook shows a matched chromatogram, the shortlist comparisons and the apple marker ranks using the compact results shipped in the repository. You can inspect them without downloading the raw acquisitions. [Worked notebook](https://github.com/glasgowcompbio/vimms/blob/620e20b/demo/untargeted/hybrid_shortlist.ipynb) · [Counts for every cohort and method](https://github.com/glasgowcompbio/vimms/blob/620e20b/demo/untargeted/reference/hybrid/comparison.csv) · [Slot assignments and supporting tables](https://github.com/glasgowcompbio/vimms/tree/620e20b/demo/untargeted/reference/hybrid)
