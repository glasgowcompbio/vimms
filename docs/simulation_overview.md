# Simulation Overview

This page summarises the typical workflow when using ViMMS to create new LC--MS/MS data. A simulation involves the following main components:

1. **Chemicals** – virtual representations of compounds to be ionised. See [Creating Chemicals](chemicals.md) for more details.
2. **Mass Spectrometer** – either an in silico model (`IndependentMassSpectrometer`) or a real instrument.
3. **Controller** – defines the fragmentation strategy, for example Top‑N DDA.
4. **Environment** – orchestrates interaction between the mass spectrometer and the controller.

## Typical Workflow

```python
from vimms.Chemicals import ChemicalMixtureCreator
from vimms.ChemicalSamplers import UniformMZFormulaSampler, UniformRTAndIntensitySampler
from vimms.Common import POSITIVE
from vimms.MassSpec import IndependentMassSpectrometer
from vimms.Controller import TopNController
from vimms.Environment import Environment

# 1. Generate chemicals
formula_sampler = UniformMZFormulaSampler(min_mz=100, max_mz=600)
rt_sampler = UniformRTAndIntensitySampler(min_rt=0, max_rt=30)
cmc = ChemicalMixtureCreator(formula_sampler, rt_and_intensity_sampler=rt_sampler)
chemicals = cmc.sample(10, ms_levels=2)

# 2. Set up a virtual mass spectrometer
ms = IndependentMassSpectrometer(POSITIVE, chemicals)

# 3. Choose a controller
controller = TopNController(
    POSITIVE, N=5, isolation_width=1, mz_tol=10, rt_tol=15, min_ms1_intensity=1000
)

# 4. Create and run the environment
env = Environment(ms, controller, min_time=0, max_time=60, out_file="run.mzML", save_eval=True)
env.run()
```

Running this example writes `run.mzML` and the evaluation data in `run.p` to the working directory.

### Adding Noise

The mass spectrometer accepts peak noise objects from `vimms.Noise` to make simulated spectra more realistic. For example:

```python
from vimms.Noise import GaussianPeakNoise

ms = IndependentMassSpectrometer(POSITIVE, chemicals, mz_noise=GaussianPeakNoise(sigma=0.01))
```

### Further Reading

* [Creating Chemicals](chemicals.md) explains how to generate chemical lists.
* [Running Controllers](controllers.md) describes available controllers and how to execute them.
* [Chromatographic Models](chromatography.md) details column offsets and drift.
* [Adding Noise](noise.md) shows how to generate more realistic spectra.
* [Evaluating Simulations](evaluation.md) covers metrics and analysis utilities.
* [Command Line Utilities](cli_tools.md) lists helper scripts.
