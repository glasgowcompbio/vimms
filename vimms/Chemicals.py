"""
Provides implementation of Chemicals objects that are used as input
to the simulation.
"""

import copy
import itertools
import pickle
from abc import ABCMeta, abstractmethod
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from vimms.ChemicalSamplers import (
    UniformRTAndIntensitySampler,
    GaussianChromatogramSampler,
    UniformMS2Sampler,
)
from vimms.Chromatograms import EmpiricalChromatogram, SplitGaussianChromatogram
from vimms.Common import (
    Formula,
    DummyFormula,
    PROTON_MASS,
    POSITIVE,
    NEGATIVE,
    C13_MZ_DIFF,
    MONO,
    load_obj,
    ADDUCT_NAMES_POS,
    ADDUCT_NAMES_NEG,
    ADDUCT_PRIOR_POS,
    ADDUCT_PRIOR_NEG,
    ADDUCT_PROFILE_PRESETS,
    validate_adduct_name,
)
from vimms.IsotopeDistribution import get_isotope_peaks
from vimms.Noise import GaussianPeakNoise
from vimms.MeasuredMatrix import MeasuredMatrix, RecordedInjection
from vimms.PeakFitting import fit_peak, overlapping_peaks
from vimms.Roi import make_roi, RoiBuilderParams


class DatabaseCompound:
    """
    A class to represent a compound stored in a database, e.g. HMDB
    """

    def __init__(
        self, name, chemical_formula, monisotopic_molecular_weight, smiles, inchi, inchikey
    ):
        """
        Creates a DatabaseCompound object
        Args:
            name: the compound name
            chemical_formula: the formula of that compound
            monisotopic_molecular_weight: the monoisotopic weight of the compound
            smiles: SMILES of the compound
            inchi: InCHI of the compound
            inchikey: InCHI key of the compound
        """
        self.name = name
        self.chemical_formula = chemical_formula
        self.monisotopic_molecular_weight = monisotopic_molecular_weight
        self.smiles = smiles
        self.inchi = inchi
        self.inchikey = inchikey


class Isotopes:
    """
    A class to represent an isotope of a chemical
    """

    def __init__(self, formula, min_prob=1e-12, max_peaks=None, max_states=4000, mass_precision=8):
        """
        Create an Isotope object
        Args:
            formula: the formula for the given isotope
        """
        self.formula = formula
        self.min_prob = min_prob
        self.max_peaks = max_peaks
        self.max_states = max_states
        self.mass_precision = mass_precision

    def get_isotopes(
        self,
        total_proportion,
        min_prob=None,
        max_peaks=None,
        max_states=None,
        mass_precision=None,
        additional_chloride=False,
    ):
        """
        Gets the isotope total proportion

        Args:
            total_proportion: the total proportion to compute

        Returns: the computed isotope total proportion

        """
        peaks = []
        atoms = self.formula.atoms
        if additional_chloride:
            atoms = {**atoms, "Cl": atoms.get("Cl", 0) + 1}
        distributions = get_isotope_peaks(
            atoms,
            total_proportion=total_proportion,
            min_prob=self.min_prob if min_prob is None else min_prob,
            max_peaks=self.max_peaks if max_peaks is None else max_peaks,
            max_states=self.max_states if max_states is None else max_states,
            mass_precision=self.mass_precision if mass_precision is None else mass_precision,
        )
        base_mz = self.formula._get_mz()
        for (mass_shift, neutron_excess), proportion in distributions:
            name = MONO if neutron_excess == 0 else f"M+{neutron_excess}"
            peaks.append((base_mz + mass_shift, proportion, name))
        return peaks


class Adducts:
    """
    A class to represent an adduct of a chemical
    """

    def __init__(
        self,
        formula,
        adduct_proportion_cutoff=0.05,
        adduct_prior_dict=None,
        adduct_profile=None,
        adduct_concentration=15.0,
    ):
        """
        Create an Adduct class

        Args:
            formula: the formula of this adduct
            adduct_proportion_cutoff: proportion cut-off of the adduct
            adduct_prior_dict: custom adduct dictionary or callable, if any
            adduct_profile: preset profile name or dict of adduct priors
            adduct_concentration: dirichlet concentration for adduct sampling
        """
        if callable(adduct_prior_dict):
            adduct_prior_dict = adduct_prior_dict(formula)

        if adduct_prior_dict is None and adduct_profile is not None:
            if isinstance(adduct_profile, str):
                adduct_prior_dict = ADDUCT_PROFILE_PRESETS.get(adduct_profile)
                if adduct_prior_dict is None:
                    raise ValueError(f"Unknown adduct profile '{adduct_profile}'")
            else:
                adduct_prior_dict = adduct_profile

        if adduct_prior_dict is None:
            self.adduct_names = {POSITIVE: ADDUCT_NAMES_POS, NEGATIVE: ADDUCT_NAMES_NEG}
            self.adduct_prior = {
                POSITIVE: np.array(
                    [ADDUCT_PRIOR_POS.get(name, 0.05) for name in ADDUCT_NAMES_POS]
                ),
                NEGATIVE: np.array(
                    [ADDUCT_PRIOR_NEG.get(name, 0.05) for name in ADDUCT_NAMES_NEG]
                ),
            }
        else:
            assert POSITIVE in adduct_prior_dict or NEGATIVE in adduct_prior_dict
            self.adduct_names = {k: list(adduct_prior_dict[k].keys()) for k in adduct_prior_dict}
            self.adduct_prior = {
                k: np.array(list(adduct_prior_dict[k].values())) for k in adduct_prior_dict
            }
        self.formula = formula
        self.adduct_proportion_cutoff = adduct_proportion_cutoff
        self.adduct_concentration = adduct_concentration
        self._validate_adduct_names()

    def get_adducts(self):
        """
        Get the adducts
        Returns: adducts in the correct proportion
        """
        adducts = {}
        proportions = self._get_adduct_proportions()
        for k in self.adduct_names:
            adducts[k] = []
            for j in range(len(self.adduct_names[k])):
                if proportions[k][j] != 0:
                    adducts[k].extend([(self._get_adduct_names()[k][j], proportions[k][j])])
        return adducts

    def _get_adduct_proportions(self):
        """
        Get adducts according to a dirichlet distribution

        Returns: adduct proportion after sampling

        """
        proportions = {}
        for k in self.adduct_prior:
            alpha = self.adduct_prior[k] * self.adduct_concentration
            alpha = np.where(alpha > 0, alpha, 0.001)
            proportions[k] = np.random.dirichlet(alpha)
            proportions[k][np.where(proportions[k] < self.adduct_proportion_cutoff)] = 0
            if proportions[k].sum() == 0:
                proportions[k] = np.zeros_like(proportions[k])
                proportions[k][np.argmax(alpha)] = 1.0
            else:
                proportions[k] = proportions[k] / proportions[k].max()
            assert len(proportions[k]) == len(self.adduct_names[k])
        return proportions

    def _get_adduct_names(self):
        """
        Get the adduct name
        Returns: adduct name

        """
        return self.adduct_names

    def _validate_adduct_names(self):
        for ionisation_mode, names in self.adduct_names.items():
            for name in names:
                validate_adduct_name(name, ionisation_mode)


class BaseChemical(metaclass=ABCMeta):
    """
    The base class for Chemical objects across all MS levels.
    Chemicals at MS level = 1 is special and should be instantiated as either Known
    or Unknown chemicals.
    For other MS levels, please use the MSN class.
    """

    __slots__ = ("ms_level", "children")

    def __init__(self, ms_level, children):
        """
        Defines a base chemical object
        Args:
            ms_level: the MS level of this chemical
            children: any children of this chemical
        """
        self.ms_level = ms_level
        self.children = children


class Chemical(BaseChemical):
    """
    The class that represents a Chemical object of MS-level 1.
    Should be realised as either Known or Unknown chemicals.
    """

    __slots__ = (
        "rt",
        "max_intensity",
        "chromatogram",
        "mz_diff",
        "base_chemical",
    )

    def __init__(self, rt, max_intensity, chromatogram, children, base_chemical):
        """
        Create a Chemical object
        Args:
            rt: the starting RT value of this chemical
            max_intensity: the maximum intensity of this chemical
            chromatogram: the chromatogram of this chemical
            children: any children of this chemical
            base_chemical: the base chemical from which this chemical is derived
        """
        ms_level = 1
        super().__init__(ms_level, children)

        self.rt = rt
        self.max_intensity = max_intensity
        self.chromatogram = chromatogram
        self.mz_diff = 0
        self.base_chemical = base_chemical

    def get_isotopes_for_adduct(self, adduct):
        """Return neutral-mass-based peaks before applying the adduct mass shift."""
        return self.isotopes

    def get_apex_rt(self):
        """
        Get the apex (highest point) RT of the chromatogram of this chemical
        Returns: the apex RT of the chromatogram

        """

        return self.rt + self.chromatogram.get_apex_rt()

    def get_min_rt(self):
        return self.chromatogram.min_rt + self.rt

    def get_max_rt(self):
        return self.chromatogram.max_rt + self.rt

    def get_original_parent(self):
        """
        Get the original base chemical in a recursive manner.
        This is necessary if the parent chemical also has another parent.
        Returns: the original base chemical

        """
        return self if self.base_chemical is None else self.base_chemical.get_original_parent()


class UnknownChemical(Chemical):
    """
    A Chemical representation from an unknown chemical formula.
    Unknown chemicals are typically created by extracting Regions-of-Interest
    from an existing mzML file.
    """

    __slots__ = ("isotopes", "adducts", "mass")

    def __init__(self, mz, rt, max_intensity, chromatogram, children=None, base_chemical=None):
        """
        Initialises an UnknownChemical object.

        Args:
            mz: the m/z value of this chemical. Unlike [vimms.Chemicals.KnownChemical][] here we
                know the m/z value but do not known the formula that generates this chemical.
            rt: the starting RT value of this chemical
            max_intensity: the maximum intensity of this chemical
            chromatogram: the chromatogram of this chemical
            children: any children of this chemical
            base_chemical: the base chemical from which this chemical is derived
        """
        super().__init__(rt, max_intensity, chromatogram, children, base_chemical)
        self.isotopes = [(mz, 1, "Mono")]  # [(mz, intensity_proportion, isotope,name)]
        self.adducts = {POSITIVE: [("M+H", 1)], NEGATIVE: [("M-H", 1)]}
        self.mass = mz

    @classmethod
    def from_observed_ion(cls, mz, rt, height, chromatogram, polarity):
        """Convert a singly charged observed m/z to the mass used by ViMMS."""
        shifts = {POSITIVE: PROTON_MASS, NEGATIVE: -PROTON_MASS}
        return cls(mz - shifts[polarity], rt, height, chromatogram)

    def sample_fragments(self, sampler):
        masses, intensities, proportion = sampler.sample(self)
        self.children = sorted(
            (MSN(m, 2, y, proportion, None, self) for m, y in zip(masses, intensities)),
            key=lambda child: child.isotopes[0],
        )

    def __repr__(self):
        return "UnknownChemical mz=%.4f rt=%.2f max_intensity=%.2f" % (
            self.isotopes[0][0],
            self.rt,
            self.max_intensity,
        )


class KnownChemical(Chemical):
    """
    A Chemical representation from a known chemical formula.
    Known chemicals have formula which are defined during creation.
    """

    def __init__(
        self,
        formula,
        isotopes,
        adducts,
        rt,
        max_intensity,
        chromatogram,
        children=None,
        include_adducts_isotopes=True,
        total_proportion=0.99,
        database_accession=None,
        base_chemical=None,
    ):
        """
        Initialises a Known chemical object

        Args:
            formula: the formula of this chemical object.
            isotopes: the isotope of this chemical object
            adducts: the adduct of this chemical object
            rt: the starting retention time value of this chemical object
            max_intensity: the maximum intensity value in the chromatogram
            chromatogram: the chromatogram of the chemical
            children: any children of the chemical
            include_adducts_isotopes: whether to include adducts and isotopes of this chemical
            total_proportion: total proportion of this chemical
            database_accession: database accession number, if any
            base_chemical: parent chemica, if any
        """
        super().__init__(rt, max_intensity, chromatogram, children, base_chemical)
        self.formula = formula
        self.mz_diff = C13_MZ_DIFF
        if include_adducts_isotopes is True:
            self.isotopes = isotopes.get_isotopes(total_proportion)
            self.adducts = adducts.get_adducts()
            if any(name == "M+Cl" for name, _ in self.adducts.get(NEGATIVE, [])):
                self.chloride_isotopes = isotopes.get_isotopes(
                    total_proportion, additional_chloride=True
                )
        else:
            mz = isotopes.get_isotopes(total_proportion)[0][0]
            self.isotopes = [(mz, 1, MONO)]
            self.adducts = {POSITIVE: [("M+H", 1)], NEGATIVE: [("M-H", 1)]}
        self.mass = self.formula.mass
        self.database_accession = database_accession

    def get_isotopes_for_adduct(self, adduct):
        if adduct != "M+Cl":
            return self.isotopes
        if not hasattr(self, "chloride_isotopes"):
            # Older pickles stored only the neutral envelope and no generation parameters.
            self.chloride_isotopes = Isotopes(self.formula).get_isotopes(
                0.99, additional_chloride=True
            )
        return self.chloride_isotopes

    def __repr__(self):
        return "KnownChemical - %r rt=%.2f max_intensity=%.2f" % (
            self.formula.formula_string,
            self.rt,
            self.max_intensity,
        )


class ChemSet:
    def reset(self):
        self.rt = 0
        self.current = []

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        pass

    @classmethod
    def to_chemset(cls, chems, filepath=None, fast=False):
        if isinstance(chems, (MemoryChems, FileChems, FastMemoryChems)):
            return chems

        if filepath is None:
            if fast:
                return FastMemoryChems(chems)
            else:
                return MemoryChems(chems)
        else:
            return FileChems(filepath)

    @staticmethod
    def dump_chems(chems, filepath):
        key = Chemical.get_min_rt
        srted = sorted(chems, key=key)
        grouped = itertools.groupby(srted, key=lambda ch: round(Chemical.get_min_rt(ch), 1))
        with open(filepath, "wb") as f:
            for k, group in grouped:
                pickle.dump(list(group), f, protocol=pickle.HIGHEST_PROTOCOL)

    def _update(self, rt, chems):
        key = Chemical.get_max_rt
        self.current.extend(chems)
        self.current.sort(key=key, reverse=True)
        while len(self.current) > 0 and Chemical.get_max_rt(self.current[-1]) < rt:
            self.current.pop()
        self.rt = rt

    @abstractmethod
    def next_chems(self, rt):
        pass


class MemoryChems(ChemSet):
    def __init__(self, local_chems):
        # logger.debug('MemoryChems initialised')
        key = Chemical.get_min_rt
        self.local_chems = sorted(local_chems, key=key)
        self.reset()

    def reset(self):
        self.pos = 0
        super().reset()

    def __iter__(self):
        return iter(self.local_chems)

    @classmethod
    def from_chems(cls, chems):
        if isinstance(chems, cls):
            return chems
        return cls(chems)

    @classmethod
    def from_path(cls, filepath):
        chems = []
        with open(filepath, "rb") as f:
            try:
                while True:
                    chems.extend(pickle.load(f))
            except EOFError:
                pass
        return cls(chems)

    def next_chems(self, rt):
        if rt < self.rt:
            self.reset()
        new_pos = self.pos
        while (
            new_pos < len(self.local_chems)
            and Chemical.get_min_rt(self.local_chems[new_pos]) <= rt
        ):
            new_pos += 1
        self._update(rt, itertools.islice(self.local_chems, self.pos, new_pos))
        self.pos = new_pos
        return np.array(list(reversed(self.current)))


# TODO: slightly faster than MemoryChems, but can be made faster with intervaltree.
class FastMemoryChems(MemoryChems):

    def __init__(self, local_chems):
        # logger.debug('FastMemoryChems initialised')
        super().reset()
        self.local_chems = np.array(local_chems)

        chem_rts = np.array([chem.rt for chem in self.local_chems])
        self.chrom_min_rts = (
            np.array([chem.chromatogram.min_rt for chem in self.local_chems]) + chem_rts
        )
        self.chrom_max_rts = (
            np.array([chem.chromatogram.max_rt for chem in self.local_chems]) + chem_rts
        )

    def next_chems(self, rt):
        idx = np.where((self.chrom_min_rts <= rt) & (rt <= self.chrom_max_rts))[0]
        return self.local_chems[idx]


class FileChems(ChemSet):
    def __init__(self, filepath):
        # logger.debug('FileChems initialised')
        self.filepath = filepath
        self.f = None
        self.reset()

    def reset(self):
        if self.f is not None:
            self.f.close()
            self.f = None
        self.pending = deque()
        self.finished = False
        super().reset()

    def __iter__(self):
        with open(self.filepath, "rb") as f:
            try:
                while True:
                    for ch in pickle.load(f):
                        yield ch
            except EOFError:
                pass

    def __exit__(self, type, value, traceback):
        if self.f is not None:
            self.f.close()

    @classmethod
    def from_path(cls, filepath, chems=None):
        if isinstance(chems, cls):
            return chems

        if chems is not None:
            cls.dump_chems(chems, filepath)

        return cls(filepath)

    def next_chems(self, rt):
        if rt < self.rt:
            self.reset()
        if self.finished:
            self._update(rt, [])
            return np.array(list(reversed(self.current)))

        if self.f is None:
            self.f = open(self.filepath, "rb")

        try:
            while not self.finished and (
                len(self.pending) == 0 or Chemical.get_min_rt(self.pending[-1]) <= rt
            ):
                try:
                    new_chems = pickle.load(self.f)
                except pickle.UnpicklingError:

                    # failed to unpickle chems previously saved using save_obj
                    # try to load again using load_obj
                    key = Chemical.get_min_rt
                    new_chems = sorted(load_obj(self.filepath), key=key)  # important to sort

                self.pending.extend(new_chems)
        except EOFError:
            self.finished = True
            self.f.close()

        new = []
        while len(self.pending) > 0 and Chemical.get_min_rt(self.pending[0]) <= rt:
            new.append(self.pending.popleft())

        self._update(rt, new)
        return np.array(list(reversed(self.current)))


class MSN(BaseChemical):
    """
    A chemical that represents an MS2+ fragment.
    """

    __slots__ = ("isotopes", "prop_ms2_mass", "parent_mass_prop", "parent")

    def __init__(self, mz, ms_level, prop_ms2_mass, parent_mass_prop, children=None, parent=None):
        """
        Initialises an MSN object

        Args:
            mz: the m/z value of this fragment peak
            ms_level: the MS level of this fragment peak
            prop_ms2_mass: proportion of MS2 mass
            parent_mass_prop: proportion from the parent MS1 mass
            children: any children
            parent: parent MS1 peak
        """
        super().__init__(ms_level, children)
        self.isotopes = [(mz, None, "MSN")]
        self.prop_ms2_mass = prop_ms2_mass
        self.parent_mass_prop = parent_mass_prop
        self.parent = parent

    def __repr__(self):
        return "MSN Fragment mz=%.4f ms_level=%d" % (self.isotopes[0][0], self.ms_level)


class ChemicalMixtureCreator:
    """
    A class to create a list of known chemical objects using simplified,
    cleaned methods.
    """

    def __init__(
        self,
        formula_sampler,
        rt_and_intensity_sampler=UniformRTAndIntensitySampler(),
        chromatogram_sampler=GaussianChromatogramSampler(),
        ms2_sampler=UniformMS2Sampler(),
        adduct_proportion_cutoff=0.05,
        adduct_prior_dict=None,
        adduct_profile=None,
        adduct_concentration=15.0,
    ):
        """
        Create a mixture of [vimms.Chemicals.KnownChemical][] objects.
        Args:
            formula_sampler: an instance of [vimms.ChemicalSamplers.FormulaSampler][] to sample
                             chemical formulae.
            rt_and_intensity_sampler: an instance of
                                      [vimms.ChemicalSamplers.RTAndIntensitySampler][] to sample
                                      RT and intensity values.
            chromatogram_sampler: an instance of
                                  [vimms.ChemicalSamplers.ChromatogramSampler][] to sample
                                  chromatograms.
            ms2_sampler: an instance of
                         [vimms.ChemicalSamplers.MS2Sampler][] to sample MS2
                         fragmentation spectra.
            adduct_proportion_cutoff: proportion of adduct cut-off
            adduct_prior_dict: custom adduct dictionary
            adduct_profile: preset name or dict of adduct priors
            adduct_concentration: dirichlet concentration for adduct sampling
        """
        self.formula_sampler = formula_sampler
        self.rt_and_intensity_sampler = rt_and_intensity_sampler
        self.chromatogram_sampler = chromatogram_sampler
        self.ms2_sampler = ms2_sampler
        self.adduct_proportion_cutoff = adduct_proportion_cutoff
        self.adduct_prior_dict = adduct_prior_dict
        self.adduct_profile = adduct_profile
        self.adduct_concentration = adduct_concentration

        # if self.database is not None:
        #     logger.debug('Sorting database compounds by masses')
        #     self.database.sort(
        #         key = lambda x: Formula(x.chemical_formula).mass)

    def sample(self, n_chemicals, ms_levels, include_adducts_isotopes=True):
        """
        Samples chemicals.

        Args:
            n_chemicals: the number of chemicals
            ms_levels: the highest MS level to generate. Typically this is 2.
            include_adducts_isotopes: whether to include adduct and isotopes or not.

        Returns: a list of [vimms.Chemicals.KnownChemical][] objects.

        """

        formula_list = self.formula_sampler.sample(n_chemicals)
        rt_list = []
        intensity_list = []
        chromatogram_list = []
        for formula, db_accession in formula_list:
            rt, intensity = self.rt_and_intensity_sampler.sample(formula)
            rt_list.append(rt)
            intensity_list.append(intensity)
            chromatogram_list.append(self.chromatogram_sampler.sample(formula, rt, intensity))
        logger.debug("Sampled rt and intensity values and chromatograms")

        # make into known chemical objects
        chemicals = []
        for i, (formula, db_accession) in enumerate(formula_list):
            rt = rt_list[i]
            max_intensity = intensity_list[i]
            chromatogram = chromatogram_list[i]
            if isinstance(formula, Formula):
                isotopes = Isotopes(formula)
                adducts = Adducts(
                    formula,
                    self.adduct_proportion_cutoff,
                    adduct_prior_dict=self.adduct_prior_dict,
                    adduct_profile=self.adduct_profile,
                    adduct_concentration=self.adduct_concentration,
                )

                chemicals.append(
                    KnownChemical(
                        formula,
                        isotopes,
                        adducts,
                        rt,
                        max_intensity,
                        chromatogram,
                        include_adducts_isotopes=include_adducts_isotopes,
                        database_accession=db_accession,
                    )
                )
            elif isinstance(formula, DummyFormula):
                chemicals.append(UnknownChemical(formula.mass, rt, max_intensity, chromatogram))
            else:
                logger.warning("Unkwown formula object: {}".format(type(formula)))

            if ms_levels == 2:
                parent = chemicals[-1]
                child_mz, child_intensity, parent_proportion = self.ms2_sampler.sample(parent)

                children = []
                for mz, intensity in zip(child_mz, child_intensity):
                    child = MSN(mz, 2, intensity, parent_proportion, None, parent)
                    children.append(child)
                children.sort(key=lambda x: x.isotopes[0])
                parent.children = children

        return chemicals


class MultipleMixtureCreator:
    """
    A class to create a list of known chemical objects in multiple
    samples (mixtures)
    """

    def __init__(
        self,
        master_chemical_list,
        group_list,
        group_dict,
        intensity_noise=GaussianPeakNoise(sigma=0.001, log_space=True),
        overall_missing_probability=0.0,
    ):
        """
        Create a chemical mixture creator.
        example

        Args:
            master_chemical_list: the master list of Chemicals to create each sample (mixture)
            group_list: a list of different groups, e.g.
                        group_list = ['control', 'control', 'case', 'case']
            group_dict: a dictionary of parameters for each group, e.g.
                        group_dict = {
                            'control': {
                                'missing_probability': 0.0,
                                'changing_probability': 0.0
                            }, 'case': {
                                'missing_probability': 0.0,
                                'changing_probability': 0.0
                            }
                        }
            intensity_noise: intensity noise. Should be an instance of [vimms.Noise.NoPeakNoise][].
            overall_missing_probability: overall missing probability across all mixtures.
        """
        self.master_chemical_list = master_chemical_list
        self.group_list = group_list
        self.group_dict = group_dict
        self.intensity_noise = intensity_noise
        self.overall_missing_probability = overall_missing_probability

        if "control" not in self.group_dict:
            self.group_dict["control"] = {}
            self.group_dict["control"]["missing_probability"] = 0.0
            self.group_dict["control"]["changing_probability"] = 0.0

        self._generate_changes()

    def _generate_changes(self):
        """
        Computes changes across groups.
        Returns: None

        """
        self.group_multipliers = {}
        for group in self.group_dict:
            self.group_multipliers[group] = {}
            missing_probability = self.group_dict[group]["missing_probability"]
            changing_probability = self.group_dict[group]["changing_probability"]
            for chemical in self.master_chemical_list:
                self.group_multipliers[group][chemical] = 1.0  # default is no change
                if np.random.rand() <= changing_probability:
                    # uniform between doubling and halving
                    self.group_multipliers[group][chemical] = np.exp(
                        np.random.rand() * (np.log(5) - np.log(0.2) + np.log(0.2))
                    )
                if np.random.rand() <= missing_probability:
                    self.group_multipliers[group][chemical] = 0.0

    def generate_chemical_lists(self):
        """
        Generates list of chemicals across mixtures (samples)

        Returns: the list of chemicals across mixtures (samples)

        """
        chemical_lists = []
        for group in self.group_list:
            new_list = []
            for chemical in self.master_chemical_list:
                if (
                    np.random.rand() < self.overall_missing_probability
                    or self.group_multipliers[group][chemical] == 0.0
                ):
                    continue  # chemical is missing overall
                new_intensity = chemical.max_intensity * self.group_multipliers[group][chemical]
                new_intensity = self.intensity_noise.get(new_intensity, 1)

                # make a new known chemical
                new_chemical = copy.deepcopy(chemical)
                new_chemical.max_intensity = new_intensity
                new_chemical.base_chemical = chemical
                new_list.append(new_chemical)
            chemical_lists.append(new_list)
        return chemical_lists


class ChemicalMixtureFromMZML:
    """
    A class to create a list of known chemical objects from an mzML file
    using simplified, cleaned methods.
    """

    def __init__(self, mzml_file_name, ms2_sampler=UniformMS2Sampler(), roi_params=None):
        """
        Create a ChemicalMixtureFromMZML class.
        Args:
            mzml_file_name: the mzML filename to extract [vimms.Chemicals.UnknownChemical][]
                            objects from.
            ms2_sampler: the MS2 sampler to use. Should be an instance of
                         [vimms.ChemicalSamplers.MS2Sampler][].
            roi_params: parameters for ROI building, as defined in [vimms.Roi.RoiBuilderParams][].
        """
        self.mzml_file_name = mzml_file_name
        self.ms2_sampler = ms2_sampler
        self.roi_params = roi_params

        if roi_params is None:
            self.roi_params = RoiBuilderParams()

        self.good_rois = self._extract_rois()
        assert len(self.good_rois) > 0

    def _extract_rois(self):
        """
        Extract good ROIs from the mzML file.
        Good ROI are ROIs that have been filtered according to certain criteria.

        Returns: the list of good ROI objects
        """
        good = make_roi(str(self.mzml_file_name), self.roi_params)
        logger.debug("Extracted {} good ROIs from {}".format(len(good), self.mzml_file_name))
        return good

    def sample(self, n_chemicals, ms_levels, source_polarity=POSITIVE):
        """
        Generate a dataset of Chemicals from the mzml file
        Args:
            n_chemicals: the number of Chemical objects. Set to None to get all the ROIs.
            ms_levels: the maximum MS level
            source_polarity: either POSITIVE or NEGATIVE

        Returns: the list of Chemicals from the mzML file.

        """
        if n_chemicals is None:
            rois_to_use = range(len(self.good_rois))
        elif n_chemicals > len(self.good_rois):
            rois_to_use = range(len(self.good_rois))
            logger.warning("Requested more chemicals than ROIs")
        else:
            rois_to_use = np.random.permutation(len(self.good_rois))[:n_chemicals]
        chemicals = []
        for roi_idx in rois_to_use:
            r = self.good_rois[roi_idx]
            mz = r.mean_mz
            rt = r.rt_list[0]  # this is in seconds
            max_intensity = max(r.intensity_list)

            # make a chromatogram object
            chromatogram = EmpiricalChromatogram(
                np.array(r.rt_list),
                np.array(r.mz_list),
                np.array(r.intensity_list),
                single_point_length=0.9,
            )

            # make a chemical
            if source_polarity in (POSITIVE, NEGATIVE):
                new_chemical = UnknownChemical.from_observed_ion(
                    mz, rt, max_intensity, chromatogram, source_polarity
                )
            else:
                logger.warning("Unknown source polarity {}", source_polarity)
                new_chemical = UnknownChemical(mz, rt, max_intensity, chromatogram)
            chemicals.append(new_chemical)

            if ms_levels == 2:
                new_chemical.sample_fragments(self.ms2_sampler)

        return chemicals


class ChemicalMixtureFromPeakTable:
    """Import one observed ion per accepted row. Retention times and half-widths use seconds."""

    @classmethod
    def from_xcms(cls, table, **kwargs):
        """Accept XCMS raw peak columns or an exported CSV for one acquisition."""
        return cls(table, **kwargs)

    def __init__(
        self,
        table,
        matrix=None,
        shape="split_gaussian",
        polarity=None,
        ppm=5,
        abundance="raw_area",
        default_widths=None,
        ms2_sampler=None,
    ):
        table = pd.read_csv(table) if isinstance(table, (str, Path)) else table.copy()
        table = table.reset_index(drop=True)
        if "feature_id" not in table:
            table["feature_id"] = [f"peak-{i+1}" for i in table.index]
        if table.feature_id.isna().any() or table.feature_id.duplicated().any():
            raise ValueError("Expected one row per feature ID in this injection")
        if shape not in ("local", "split_gaussian") or ppm <= 0 or not np.isfinite(ppm):
            raise ValueError("Invalid shape or mass tolerance")
        if isinstance(matrix, (str, Path)):
            matrix = MeasuredMatrix.read(matrix, polarity=polarity)
        if matrix is not None and polarity not in (None, matrix.polarity):
            raise ValueError("Peak polarity differs from source scan polarity")
        self.polarity = polarity or (matrix.polarity if matrix is not None else POSITIVE)
        if self.polarity not in (POSITIVE, NEGATIVE):
            raise ValueError("Unknown source polarity")
        self.ms2_sampler = ms2_sampler
        self._chemicals = []
        self.residual = None
        reserved = set()
        if matrix is not None:
            bounds = table[["rtmin", "rtmax"]].to_numpy(dtype=float)
            if not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
                raise ValueError("Expected finite XCMS integration bounds with rtmin <= rtmax")
            reserved = overlapping_peaks(table, ppm)
            residual = [y.astype(float, copy=True) for _, y in matrix.spectra]
        elif shape == "local":
            raise ValueError("Local replay requires source scans")
        records = []
        for row in table.itertuples():
            if not np.isfinite([row.rt, row.mz]).all() or row.mz <= 0:
                raise ValueError("Invalid peak time or mass")
            if row.Index in reserved:
                values, info = None, {"status": "overlap"}
            elif matrix is not None:
                values, info = fit_peak(matrix, row, ppm, shape, residual)
            else:
                widths = (getattr(row, "left_hwhm", np.nan), getattr(row, "right_hwhm", np.nan))
                assumed = not np.isfinite(widths).all()
                if assumed and default_widths is None:
                    raise ValueError("Supply both half-widths or default_widths")
                chrom = SplitGaussianChromatogram(*(default_widths if assumed else widths))
                field = {"raw_area": "into", "corrected_area": "intb", "height": "maxo"}[abundance]
                value = float(getattr(row, field))
                if not np.isfinite(value) or value <= 0:
                    raise ValueError("Expected a finite positive peak abundance")
                height = (
                    value
                    if abundance == "height"
                    else value / np.trapezoid(chrom.intensities, chrom.rts)
                )
                values = row.mz, row.rt - chrom.get_apex_rt(), height, chrom
                info = {"status": "fitted", "assumed_widths": assumed}
            if values is not None:
                info["chemical_index"] = len(self._chemicals)
                self._chemicals.append(
                    UnknownChemical.from_observed_ion(*values, polarity=self.polarity)
                )
            records.append({"feature_id": row.feature_id, **info})
        self.provenance = (
            pd.DataFrame(records)
            if records
            else pd.DataFrame(columns=["feature_id", "status", "chemical_index"])
        )
        if matrix is not None:
            self.residual = matrix.with_spectra(
                [(m[y > 0], y[y > 0]) for (m, _), y in zip(matrix.spectra, residual)]
            )

    def sample(
        self, n_chemicals=None, ms_levels=1, source_polarity=None, *, rng=None, ms2_sampler=None
    ):
        """Return a new list of imported chemicals, optionally with sampled MS2 fragments."""
        if ms_levels not in (1, 2) or source_polarity not in (None, self.polarity):
            raise ValueError("Unsupported MS level or source polarity")
        result = self._chemicals
        if n_chemicals is not None and n_chemicals < len(result):
            rng = np.random.default_rng() if rng is None else rng
            result = [result[i] for i in rng.choice(len(result), n_chemicals, replace=False)]
        result = copy.deepcopy(result)
        if ms_levels == 2:
            sampler = ms2_sampler or self.ms2_sampler or UniformMS2Sampler()
            for chemical in result:
                chemical.sample_fragments(sampler)
        return result

    def reconstructed_injection(self):
        """Pair every fitted ion with the matching residual, independently of subset sampling."""
        if self.residual is None:
            raise ValueError("Reconstructing an injection requires source scans")
        return RecordedInjection(self.residual, tuple(self.sample()))


def get_pooled_sample(dataset_list):
    """
    Takes a list of datasets and creates a pooled dataset from them

    Args:
        dataset_list: a list of datasets, each containing Chemical objects

    Returns: combined list where the datasets have been pooled

    """
    n_datasets = len(dataset_list)
    all_chems = np.array([item for sublist in dataset_list for item in sublist])
    unique_parents = list(set([chem.base_chemical for chem in all_chems]))
    # create dataset
    dataset = []
    for chem in unique_parents:
        matched_chemicals = all_chems[np.where(all_chems == chem)[0]]
        new_intensity = sum([mchem.max_intensity for mchem in matched_chemicals]) / n_datasets
        new_chem = copy.deepcopy(chem)
        new_chem.max_intensity = new_intensity
        dataset.append(new_chem)
    return dataset
