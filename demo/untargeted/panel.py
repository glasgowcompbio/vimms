"""Reference compound panel used in the untargeted LC–MS experiments."""

from vimms.Chemicals import Isotopes, KnownChemical, MSN
from vimms.Chromatograms import FunctionalChromatogram
from vimms.Common import Formula, POSITIVE

# Synthetic analytes. Formulas determine masses, not structural identifications.
# ID, formula, reference apex (seconds), designed case/control ratio.
PANEL = [
    ("C01", "C6H12O6", 16, 2),
    ("C02", "C9H11NO2", 34, 2),
    ("C03", "C14H18N2O5", 54, 2),
    ("C04", "C10H14N2", 45, 0.5),
    ("C05", "C12H22O11", 78, 0.5),
    ("C06", "C8H10N4O2", 54, 1),
    ("C07", "C6H8O7", 25, 1),
    ("C08", "C8H9NO2", 67, 1),
    ("C09", "C16H32O2", 90, 1),
    ("C10", "C9H8O4", 84, 1),
    ("C11", "C11H12N2O2", 100, 1),
    ("C12", "C5H11NO2", 111, 0),
]


def benchmark_chemical(formula, apex, height):
    formula = Formula(formula)
    isotopes = Isotopes(formula)
    chrom = FunctionalChromatogram("normal", [0, 2.4])
    chem = KnownChemical(
        formula,
        isotopes,
        None,
        apex - chrom.get_apex_rt(),
        height,
        chrom,
        include_adducts_isotopes=False,
    )
    chem.isotopes = isotopes.get_isotopes(0.99)
    chem.adducts = {POSITIVE: [("M+H", 1.0), ("M+Na", 0.32)]}
    chem.children = [MSN(chem.mass * 0.6, 2, 1.0, 0.4, parent=chem)]
    return chem
