---
nav_exclude: true
---
# Creating Chemicals

Chemicals are the essential components run through the simulated LC-MS/MS process in ViMMS. There are two main types: [`Known Chemicals`][vimms.Chemicals.KnownChemical] and [`Unknown Chemicals`][vimms.Chemicals.UnknownChemical].

## Known Chemicals

Known chemicals refer to substances with identified properties and are represented by their formulae. They can be sampled from databases such as HMDB or from specific distributions using classes extending the [`Formula Sampler`][vimms.ChemicalSamplers.FormulaSampler]. Current options include:

- [`DatabaseFormulaSampler`][vimms.ChemicalSamplers.DatabaseFormulaSampler]: samples formulas from a provided database.
- [`UniformMZFormulaSampler`][vimms.ChemicalSamplers.UniformMZFormulaSampler]: samples formulas uniformly in a defined m/z range.
- [`PickEverythingFormulaSampler`][vimms.ChemicalSamplers.PickEverythingFormulaSampler]: samples all formulas from a database.
- [`EvenMZFormulaSampler`][vimms.ChemicalSamplers.EvenMZFormulaSampler]: creates evenly spaced m/z, primarily for test cases.
- [`MZMLFormulaSampler`][vimms.ChemicalSamplers.MZMLFormulaSampler]: samples m/z values from a histogram of m/z derived from a user-supplied mzML file.

After generating a list of formula objects, you can use the [`Chemical Mixture Creator`][vimms.Chemicals.ChemicalMixtureCreator] class to produce chemical datasets for simulation:

```python
from vimms.Chemicals import ChemicalMixtureCreator
from vimms.ChemicalSamplers import UniformMZFormulaSampler

df = UniformMZFormulaSampler(min_mz=100, max_mz=500)
cm = ChemicalMixtureCreator(df)
chemicals = cm.sample(100, 2)  # sample 100 chemicals up to MS2
```

ViMMS offers many options to specify formula samplers and customize the generated RT, intensity, chromatograms, and MS2 peaks for a Chemical object. 

You can explore these functionalities further with our notebooks demonstrating the creation of [purely simulated chemicals](https://github.com/glasgowcompbio/vimms/blob/main/demo/01.%20Data/03.%20Generating%20Sets%20of%20Chemicals%20with%20the%20ChemicalMixtureCreator%20class.ipynb) and [HMDB-sampled chemicals](https://github.com/glasgowcompbio/vimms/blob/main/demo/01.%20Data/01.%20Extracting%20Chemicals%20from%20HMDB.ipynb).

## Unknown Chemicals

Unknown chemicals are those without identifiable properties, typically extracted from existing mzML files. These could come from prior runs on an actual mass spectrometer. Each peak picked is presumed to correspond to a chemical, and their identities remain unknown. As fragmentation strategies operate without needing to know chemical identities, this presumption suffices for our simulation process.

For an example of how to extract unknown chemicals from existing mzML files, see this [notebook](https://github.com/glasgowcompbio/vimms/blob/main/demo/01.%20Data/02.%20Extracting%20Chemicals%20from%20an%20mzML%20file.ipynb).
### Multi-sample Mixtures

For experiments involving multiple samples, `MultipleMixtureCreator` can introduce group specific intensity changes and missing values. Provide a master list of chemicals and a description of each sample group:

```python
from vimms.Chemicals import MultipleMixtureCreator

mm = MultipleMixtureCreator(
    chemicals,
    group_list=["control", "case"],
    group_dict={"case": {"missing_probability": 0.1, "changing_probability": 0.2}},
)
mixtures = mm.generate_chemical_lists()
```

Each entry in `mixtures` represents the chemicals for a single sample.

### Building Datasets from mzML

Existing mzML files can be converted into chemical lists using `ChemicalMixtureFromMZML`. The ROIs are extracted and converted to `UnknownChemical` objects so that real data can be resimulated or combined with synthetic chemicals.

```python
from vimms.Chemicals import ChemicalMixtureFromMZML
cm = ChemicalMixtureFromMZML("example.mzML")
chemicals = cm.sample(n_chemicals=None, ms_levels=2)
```

### Generating chemicals from picked LC–MS peaks

Use `ChemicalMixtureFromMZML` to discover regions of interest in a raw injection. When XCMS has already picked peaks in an individual injection, its sibling `ChemicalMixtureFromPeakTable` accepts the raw-time peak table. Both return standard `UnknownChemical` objects through `sample(n_chemicals, ms_levels)`. Each observation represents one ion. A shared molecular identity for two observations requires independent evidence.

```python
from vimms.Chemicals import ChemicalMixtureFromPeakTable
from vimms.Environment import Environment
from vimms.MeasuredMatrix import MeasuredMatrix

recording = MeasuredMatrix.read("control.mzML")
fit = ChemicalMixtureFromPeakTable.from_xcms(
    "control_peaks.csv", matrix=recording, shape="split_gaussian", ppm=5
)
chemicals = fit.sample()  # Use with the usual mass spectrometer and controller
injection = fit.reconstructed_injection()
Environment.from_measured_matrix(injection, output="replay.mzML").run()
```

For an input file that omits polarity, pass `polarity=NEGATIVE` to `MeasuredMatrix.read` for a negative-mode run. ViMMS checks declared polarities against that choice.

The table supplies the observed `mz`, apex `rt` and integration bounds `rtmin` and `rtmax` in seconds. ViMMS estimates the background from the three flanking scans on either side, assigns positive excess to the fitted ion and retains the remaining counts in a residual spectrum. Features with overlapping mass and time windows, fewer than six supported scans, or insufficient evidence for an apex and two half-height crossings stay in the residual. Inspect `fit.provenance` for the outcome of each row. With `shape="local"`, the imported chromatogram follows the assigned scan intensities. A split Gaussian smooths the peak using separate rising and falling half-widths and preserves the assigned integrated area over the model's support.

For table-only simulation, supply `left_hwhm` and `right_hwhm` in seconds, or pass `default_widths=(left, right)` to fill each missing half-width. Select `abundance="raw_area"` for XCMS `into`, `"corrected_area"` for `intb`, or `"height"` for `maxo`. Pass `polarity=NEGATIVE` for negative ions. Table-only fits support chemical sampling. Reconstructing an injection requires the original centroid scans.

Sampling a subset changes the mixture you retrieve. Calling `fit.reconstructed_injection()` always pairs the complete set of fitted ions with the residual from the same fit. Additional chemicals can be passed as the second argument of `Environment.from_measured_matrix`. [Recorded injection experiment](untargeted.md#public-data-shortlist-study)
