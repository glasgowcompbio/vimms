# test deisotoping and isotope generation

import numpy as np
import pytest

from vimms.Chemicals import Isotopes, Adducts
from vimms.Common import (
    Formula,
    ADDUCT_DEFINITIONS,
    ADDUCT_NAMES_NEG,
    ADDUCT_NAMES_POS,
    ADDUCT_PRIOR_NEG,
    ADDUCT_PRIOR_POS,
    ADDUCT_TERMS,
    NEGATIVE,
    POSITIVE,
    PROTON_MASS,
    validate_adduct_name,
)
from vimms.Deisotoping import Deisotoper
from vimms.MassSpecUtils import adduct_transformation


def test_isotope_distribution_multi_element():
    formula = Formula("C10H16N2O2S")
    isotopes = Isotopes(formula)
    peaks = isotopes.get_isotopes(total_proportion=0.99)

    proportions = [peak[1] for peak in peaks]
    mzs = [peak[0] for peak in peaks]

    assert len(peaks) > 1
    assert np.isclose(sum(proportions), 1.0, atol=1e-6)
    assert all(mzs[i] < mzs[i + 1] for i in range(len(mzs) - 1))


def test_isotope_distribution_chlorine_m2_peak():
    formula = Formula("C5H10Cl2")
    isotopes = Isotopes(formula)
    peaks = isotopes.get_isotopes(total_proportion=0.99)

    mono_mz = peaks[0][0]
    deltas = [mz - mono_mz for mz, _, _ in peaks[1:]]

    assert any(np.isclose(delta, 1.997, atol=0.01) for delta in deltas)


def test_adduct_terms_chloride_uses_chloride_anion_mass():
    # [M+Cl]- uses Cl- (atomic mass + electron mass), not neutral Cl.
    from vimms.Common import ELECTRON_MASS, NATURAL_ISOTOPES

    _, cl_shift = ADDUCT_TERMS["M+Cl"]
    cl_atomic = NATURAL_ISOTOPES["Cl"][0][0]
    assert np.isclose(cl_shift - cl_atomic, ELECTRON_MASS, atol=1e-12)


def test_default_positive_adducts_exclude_unsupported_dimers():
    assert "2M+H" not in ADDUCT_NAMES_POS
    assert "2M+NH4" not in ADDUCT_NAMES_POS
    assert "2M+H" not in ADDUCT_PRIOR_POS
    assert "2M+NH4" not in ADDUCT_PRIOR_POS
    assert "2M+H" not in ADDUCT_TERMS
    assert "2M+NH4" not in ADDUCT_TERMS


def test_derived_adduct_constants_are_consistent():
    expected_pos = [
        name
        for name, definition in ADDUCT_DEFINITIONS.items()
        if definition["polarity"] == POSITIVE and definition["prior"] is not None
    ]
    expected_neg = [
        name
        for name, definition in ADDUCT_DEFINITIONS.items()
        if definition["polarity"] == NEGATIVE and definition["prior"] is not None
    ]

    assert ADDUCT_NAMES_POS == expected_pos
    assert ADDUCT_NAMES_NEG == expected_neg
    assert ADDUCT_PRIOR_POS == {
        name: ADDUCT_DEFINITIONS[name]["prior"] for name in ADDUCT_NAMES_POS
    }
    assert ADDUCT_PRIOR_NEG == {
        name: ADDUCT_DEFINITIONS[name]["prior"] for name in ADDUCT_NAMES_NEG
    }
    assert ADDUCT_TERMS == {
        name: definition["term"] for name, definition in ADDUCT_DEFINITIONS.items()
    }


def test_unsupported_dimer_adducts_raise_clear_error():
    formula = Formula("C10H20")

    with pytest.raises(ValueError, match="multimer isotope envelopes"):
        Adducts(formula, adduct_prior_dict={POSITIVE: {"2M+H": 1.0}})

    with pytest.raises(ValueError, match="multimer isotope envelopes"):
        Adducts(formula, adduct_prior_dict={POSITIVE: {"2M+NH4": 1.0}})


def test_potassium_adduct_uses_corrected_name():
    assert "M+2K-H" in ADDUCT_NAMES_POS
    assert "M+2K-H" in ADDUCT_PRIOR_POS
    assert ADDUCT_TERMS["M+2K-H"] == (1, 76.919040)
    assert "M+2K+H" not in ADDUCT_NAMES_POS
    assert "M+2K+H" not in ADDUCT_PRIOR_POS
    assert "M+2K+H" not in ADDUCT_TERMS

    formula = Formula("C10H20")
    with pytest.raises(ValueError, match="use 'M\\+2K-H' instead"):
        Adducts(formula, adduct_prior_dict={POSITIVE: {"M+2K+H": 1.0}})


def test_adduct_validation_rejects_wrong_polarity():
    with pytest.raises(ValueError, match="defined for ionisation mode"):
        validate_adduct_name("M+H", NEGATIVE)


def test_isotope_distribution_keeps_prominent_halogen_high_mass_peaks():
    chlorinated = Isotopes(Formula("C30H40Cl2O5S2")).get_isotopes(total_proportion=0.99)
    chlorinated_deltas = [mz - chlorinated[0][0] for mz, _, _ in chlorinated[1:]]

    brominated = Isotopes(Formula("C60H100Br2O10")).get_isotopes(total_proportion=0.99)
    brominated_deltas = [mz - brominated[0][0] for mz, _, _ in brominated[1:]]

    assert len(chlorinated) > 20
    assert any(np.isclose(delta, 3.994, atol=0.02) for delta in chlorinated_deltas)
    assert len(brominated) > 20
    assert any(np.isclose(delta, 6.003, atol=0.02) for delta in brominated_deltas)


def test_isotope_distribution_warns_when_explicit_peak_cap_truncates():
    formula = Formula("C30H40Cl2O5S2")
    isotopes = Isotopes(formula)

    with pytest.warns(RuntimeWarning, match="max_peaks prevented"):
        peaks = isotopes.get_isotopes(total_proportion=0.99, max_peaks=20)

    assert len(peaks) == 20


def test_isotope_distribution_preserves_mono_when_filtered():
    formula = Formula("C500H1000")
    isotopes = Isotopes(formula)
    peaks = isotopes.get_isotopes(total_proportion=0.99, min_prob=0.01)

    assert np.isclose(peaks[0][0], formula.mass, atol=1e-6)


def test_deisotoper_recovers_mono():
    formula = Formula("C10H16N2O2S")
    isotopes = Isotopes(formula)
    adducts = Adducts(formula, adduct_prior_dict={POSITIVE: {"M+H": 1.0}})
    adduct_name = adducts.get_adducts()[POSITIVE][0][0]
    mul, add = ADDUCT_TERMS[adduct_name]

    peaks = []
    for mz, proportion, _ in isotopes.get_isotopes(total_proportion=0.99):
        adducted_mz = adduct_transformation(mz, mul, add)
        peaks.append((adducted_mz, proportion * 1e5))

    deisotoper = Deisotoper(ppm_tolerance=10.0, max_charge=1, min_isotopes=2)
    clusters = deisotoper.deisotope(peaks)

    assert len(clusters) == 1
    expected_mz = formula.mass + PROTON_MASS
    assert np.isclose(clusters[0].monoisotopic_mz, expected_mz, atol=1e-3)


def test_deisotoper_handles_m_plus_2_only():
    peaks = [(100.0, 1e5), (101.997, 6e4)]
    deisotoper = Deisotoper(ppm_tolerance=10.0, max_charge=1, min_isotopes=2)
    clusters = deisotoper.deisotope(peaks)

    assert len(clusters) == 1
    assert np.isclose(clusters[0].monoisotopic_mz, 100.0, atol=1e-6)


def test_ms_deisotope_recovers_known_precursor():
    pytest.importorskip("ms_deisotope", exc_type=ModuleNotFoundError)
    from vimms.Deisotoping import deisotope_with_ms_deisotope

    peaks = [(500.0, 1e5), (501.00335, 3e4), (502.0067, 5e3)]
    result = deisotope_with_ms_deisotope(peaks, charge_range=(1, 1))
    peak = max(result.peak_set, key=lambda peak: peak.intensity)
    assert peak.charge == 1
    assert [point.mz for point in peak.envelope][:2] == pytest.approx([500.0, 501.00335])
    assert peak.neutral_mass == pytest.approx(500.0 - PROTON_MASS, abs=1e-4)


def test_nominal_isotope_labels():
    envelope = Isotopes(Formula("Cl2")).get_isotopes(1.0)
    assert [label for _, _, label in envelope] == ["Mono", "M+2", "M+4"]


def test_deisotoper_keeps_peak_assignments_disjoint():
    spacing = 1.0033548378
    peaks = [(100, 1e5), (100 + spacing / 2, 6e4), (100 + spacing, 2e4)]
    clusters = Deisotoper().deisotope(peaks)
    assert [cluster.peak_indices for cluster in clusters] == [(0, 2)]
