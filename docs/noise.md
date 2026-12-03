# Adding Noise

These examples use the chemical list from the [simulation overview](simulation_overview.md).

## Peak measurements

Pass a noise model to `mz_noise` or `intensity_noise`. Here the standard deviation of the m/z error is 0.01 Da and the intensity varies in log space.

```python
from vimms.Common import POSITIVE
from vimms.MassSpec import IndependentMassSpectrometer
from vimms.Noise import GaussianPeakNoise

ms = IndependentMassSpectrometer(
    POSITIVE, chemicals,
    mz_noise=GaussianPeakNoise(sigma=0.01),
    intensity_noise=GaussianPeakNoise(sigma=0.05, log_space=True),
)
```

Use `GaussianPeakNoiseLevelSpecific` to set a different standard deviation for each MS level.

## Background peaks

`UniformSpikeNoise` adds random peaks across the scan window. The density is the number of peaks per unit of m/z.

```python
from vimms.Noise import UniformSpikeNoise

ms = IndependentMassSpectrometer(
    POSITIVE, chemicals, spike_noise=UniformSpikeNoise(density=0.1, max_val=1000)
)
```

## Retention-time variation

Apply a column to the chemicals before constructing the mass spectrometer. This example adds independent retention-time offsets with a standard deviation of two seconds.

```python
from vimms.Column import LinearColumn

column = LinearColumn.from_fixed_offsets(chemicals, noise_sd=2, intercept_term=0, linear_term=0)
ms = IndependentMassSpectrometer(POSITIVE, column.get_dataset())
```

See [Chromatographic Models](chromatography.md) for systematic drift across injections.
