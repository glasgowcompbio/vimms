# Does grouping ions improve a ten-target follow-up shortlist?

Multiple detected ions can come from one changing compound. With ten MS/MS follow-up slots, a lab can spend several slots on the same compound. The study asks how many distinct changing parents are represented among the ten selected ions, and whether a simulated matrix predicts the gain or loss from grouping.

## One physical injection, three digital acquisitions

| Acquisition | What supplies the MS1 signal |
| --- | --- |
| Measured | Recorded control centroids plus known digital spikes |
| Reconstructed | The complete set of fitted ions, the signal left in the same recording after fitting, and the same spikes |
| Peaks only | The same fitted ions and spikes on the original scan schedule |

ViMMS evaluates each added chemical at the recorded times in the recorded scan windows. The input signal already includes instrument noise. Unresolved additions are combined using intensity-weighted mass. Designed compounds are added digitally, so this experiment does not measure ion suppression from physically adding material to the vial.

A control donor supplies two acquisitions, one for each condition. A cohort uses one twelve-compound panel. Six parents change. The final donor is held out of the empirical width and intensity calibration. The seeded run order, parent abundances, shifts, adduct ratios and spike truth are shared by the three arms of each technical replicate. Cropping a window recalibrates and places the panel within that window.

## Run from raw data

From the source checkout, install the `mzxml` extra with `poetry install -E mzxml` for the dialysate inputs and Docker for the pinned Bioconductor image. The reference command processes six unspiked dialysate injections, forty apple acquisitions and two authentic apple standard mixtures. The source manifest also identifies the published apple marker table. Allow several hours for peak detection and CAMERA grouping, and use a new output directory.

```bash
python -m demo.untargeted.hybrid_study run --preset reference \
    --data-dir ./study/raw --output-dir ./study/results --fetch
```

Omit `--fetch` when the raw inputs are already present. The runner checks SHA-256 hashes. The dialysate fetch reads only the six compressed members of the versioned archive. The runner prepares per-injection XCMS bounds, acquires the paired spectra, performs blind feature ranking, scores the selected slots, verifies held-out replay and collects the notebook tables in `report/`. Read `design.json`, `panel.csv`, `design_samples.csv` and `truth.csv.gz` inside each synthetic cohort to audit its inputs. Each arm has its own XCMS export, processing log and selected slots. [Dialysate data](https://doi.org/10.5281/zenodo.17228661) · [Apple data](https://www.ebi.ac.uk/metabolights/MTBLS59) · [Published apple markers](https://github.com/cran/BioMark/blob/master/data/SpikePos.RData)

## Ranking and interpretation

XCMS detects and aligns features from acquisitions labelled by condition. CAMERA groups candidates by elution time, then calculates within-injection peak-shape or across-injection abundance correlations. The same ranking rule is applied to individual features and each group's highest-ranked representative. Features must be detected in at least half of either arm. They are ranked by absolute log₂ median area ratio using half the tenth percentile of positive observed areas as the additive floor, then by abundance and feature ID to break ties.

Each selected representative can earn credit for one distinct changing parent. An ambiguous match earns no credit, including a measured background signal at least 10% of the corresponding designed peak height in the mass and time gate. Unknown ions from the original matrix can occupy slots. In apple, compare the selected representatives against independently supported published ions, first using intact ions compatible with each standard and then including its published associated ions. The three real contrasts each share the same ten controls. The notebook can be rerun against a new output directory by pointing the environment variable `VIMMS_STUDY_REPORT` at its `report/` subdirectory.

The four simulation designs are the full dialysate gradient, the 560–640 s dialysate interval, and two 385–470 s apple designs. The seed-101 apple design also attempts OBI-Warp on all three arms and scores all three on recorded retention times. The seed-102 apple design places C03 and C06 at the same nominal apex, halves C06 in cases and fixes the adduct ratio. This recreation starts from public benchmark commit `3052c69`. The earlier local code, exact spike draws and per-slot reference files were unavailable. Historical counts in `earlier_shortlists.csv` come from the earlier report. New outputs include per-slot evidence, and the notebook compares the counts for which a historical value was reported.

The optional 120-setting dialysate sweep can reuse the reference run's per-donor bounds. It crosses five seeds, three C06 responses, four C03–C06 spacings and two adduct settings.

```bash
python -m demo.untargeted.hybrid_grid --data-dir ./study/raw \
    --reference-dir ./study/results --output-dir ./study/grid
```
