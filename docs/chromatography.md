# Chromatographic Models

Retention times and chromatographic behaviour of chemicals are controlled by the `Column` classes. A column assigns each chemical an offset and optional drift that modifies its chromatogram.

## Clean Columns

`CleanColumn` preserves each chemical’s retention time. Use the chemical list from the simulation overview.

```python
from vimms.Column import CleanColumn

column = CleanColumn(chemicals)
reference_sample = column.get_dataset()
```

## Linear Drift

`LinearColumn` shifts each retention time by an intercept in seconds plus a slope times its original apex time. This example shifts a peak at 100 seconds by 3 seconds.

```python
from vimms.Column import LinearColumn

col = LinearColumn.from_fixed_offsets(chemicals, noise_sd=0, intercept_term=2, linear_term=0.01)
drifted_sample = col.get_dataset()
```

Drift can help emulate column ageing or temperature effects between samples.

## Empirical Chromatograms

Chemicals generated from mzML files use `EmpiricalChromatogram` objects that reproduce observed intensities. You can also define functional chromatograms via distributions such as Gaussian or Gamma by creating `FunctionalChromatogram` instances.

See [`vimms.Column`](api/column.md) and [`vimms.Chromatograms`](api/chemicals.md) for complete details.
