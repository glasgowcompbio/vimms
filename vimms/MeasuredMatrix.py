"""Recorded centroid MS1 spectra on their original acquisition schedule."""

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pymzml
from scipy.io import netcdf_file

from vimms.Common import (
    DEFAULT_MS1_SCAN_WINDOW,
    INITIAL_SCAN_ID,
    NEGATIVE,
    POSITIVE,
    ScanParameters,
    get_default_scan_params,
)


@dataclass(frozen=True)
class RecordedInjection:
    """Background scans and the complete set of fitted ions removed from those scans."""

    matrix: "MeasuredMatrix"
    chemicals: tuple


class MeasuredMatrix:
    """MS1 retention times (seconds), centroid arrays and per-scan acquisition windows."""

    def __init__(self, times, spectra, windows=DEFAULT_MS1_SCAN_WINDOW, polarity=POSITIVE):
        self.times = np.asarray(times, dtype=float)
        self.spectra = tuple((np.asarray(m), np.asarray(y)) for m, y in spectra)
        self.polarity = polarity
        if polarity not in (POSITIVE, NEGATIVE):
            raise ValueError("Unknown acquisition polarity")
        if self.times.ndim != 1 or not len(self.times) or len(self.times) != len(self.spectra):
            raise ValueError("Supply one time per MS1 spectrum")
        if not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0):
            raise ValueError("Scan times must be finite and strictly increasing")
        self.windows = np.broadcast_to(np.asarray(windows, float), (len(self.times), 2))
        if not np.isfinite(self.windows).all() or np.any(self.windows[:, 0] >= self.windows[:, 1]):
            raise ValueError("Invalid scan mass window")
        for m, y in self.spectra:
            if m.ndim != 1 or y.shape != m.shape or np.any(m[1:] < m[:-1]):
                raise ValueError("Expected sorted centroid masses with one intensity per mass")
            if not np.isfinite(m).all() or not np.isfinite(y).all() or np.any(y < 0):
                raise ValueError("Invalid centroid values")

    @classmethod
    def read(cls, path, polarity=None):
        """Read centroid MS1 scans, using the supplied polarity for unlabelled acquisitions."""
        path = Path(path)
        readers = {".cdf": _cdf_scans, ".mzxml": _mzxml_scans, ".mzml": _mzml_scans}
        reader = readers.get(path.suffix.lower())
        if reader is None:
            raise ValueError(f"Unsupported acquisition format: {path.suffix}")
        rows = list(reader(path))
        if not rows:
            raise ValueError("No MS1 scans")
        times, spectra, windows, polarities = zip(*rows)
        declared = set(polarities) | {polarity}
        declared.discard(None)
        if len(declared) > 1:
            raise ValueError("Polarity differs between MS1 scans or from the supplied polarity")
        return cls(times, spectra, windows, next(iter(declared), POSITIVE))

    @property
    def end_time(self):
        """Exclusive loop bound immediately after the last recorded scan."""
        return np.nextafter(self.times[-1], np.inf)

    def scan_parameters(self):
        return [
            get_default_scan_params(
                polarity=self.polarity,
                default_ms1_scan_window=tuple(window),
                scan_id=INITIAL_SCAN_ID + i,
            )
            for i, window in enumerate(self.windows)
        ]

    def validate_scan(self, index, rt, params):
        window = (params.get(ScanParameters.FIRST_MASS), params.get(ScanParameters.LAST_MASS))
        if (
            params.get(ScanParameters.MS_LEVEL) != 1
            or params.get(ScanParameters.POLARITY) != self.polarity
            or rt != self.times[index]
            or not np.array_equal(window, self.windows[index])
        ):
            raise ValueError("Recorded acquisition requires its original MS1 schedule and windows")

    def window(self, start, end):
        lo, hi = self.times.searchsorted(start), self.times.searchsorted(end, side="right")
        return MeasuredMatrix(
            self.times[lo:hi], self.spectra[lo:hi], self.windows[lo:hi], self.polarity
        )

    def ion_trace(self, mz, ppm, scans=slice(None)):
        """Sum centroid counts within a mass tolerance for each selected MS1 scan."""
        low, high = mz * (1 - ppm * 1e-6), mz * (1 + ppm * 1e-6)
        return np.array(
            [
                counts[masses.searchsorted(low): masses.searchsorted(high, "right")].sum()
                for masses, counts in self.spectra[scans]
            ]
        )

    def with_spectra(self, spectra):
        return MeasuredMatrix(self.times, spectra, self.windows, self.polarity)

    def empty(self):
        """Keep the scan schedule and windows for a chemicals-only acquisition."""
        return self.with_spectra([(np.array([]), np.array([]))] * len(self.times))

    def mix(self, index, added_mz, added_intensity, ppm):
        """Merge unresolved additions with their nearest recorded centroid, conserving counts."""
        mz, intensity = self.spectra[index]
        added_mz = np.asarray(added_mz, dtype=float)
        added_intensity = np.asarray(added_intensity, dtype=float)
        if added_mz.ndim != 1 or added_mz.shape != added_intensity.shape:
            raise ValueError("Supply one intensity per added centroid")
        if (
            not np.isfinite(added_mz).all()
            or not np.isfinite(added_intensity).all()
            or np.any(added_intensity < 0)
        ):
            raise ValueError("Invalid added centroid values")
        positive = added_intensity > 0
        if not positive.any():
            return mz, intensity
        added_mz, added_intensity = added_mz[positive], added_intensity[positive]
        # Coalesce unresolved simulated ions before adding them to the measured centroids.
        order = np.argsort(added_mz, kind="stable")
        masses, heights = [], []
        for m, y in zip(added_mz[order], added_intensity[order]):
            if heights and m - masses[-1] <= m * ppm * 1e-6:
                total = heights[-1] + y
                masses[-1] += (m - masses[-1]) * y / total
                heights[-1] = total
            else:
                masses.append(m)
                heights.append(y)
        if not len(mz):
            return np.asarray(masses), np.asarray(heights)
        mass_out, counts_out = mz.astype(float, copy=True), intensity.astype(float, copy=True)
        extra_mass, extra_counts = [], []
        for m, y in zip(masses, heights):
            i = mz.searchsorted(m)
            idx = min(range(max(0, i - 1), min(i + 1, len(mz))), key=lambda k: abs(mz[k] - m))
            if abs(mz[idx] - m) <= m * ppm * 1e-6:
                counts_out[idx] += y
                mass_out[idx] += (m - mass_out[idx]) * y / counts_out[idx]
            else:
                extra_mass.append(m)
                extra_counts.append(y)
        if not extra_mass:
            return mass_out, counts_out
        masses = np.r_[mass_out, extra_mass]
        counts = np.r_[counts_out, extra_counts]
        order = masses.argsort(kind="stable")
        return masses[order], counts[order]


def _cdf_scans(path):
    with netcdf_file(path, mmap=False) as f:
        if b"profile" in getattr(f, "experiment_type", b"").lower():
            raise ValueError("Expected centroid MS1 spectra")
        recorded = getattr(f, "test_ionization_polarity", b"").lower()
        polarity = None
        if b"negative" in recorded:
            polarity = NEGATIVE
        if b"positive" in recorded:
            if polarity == NEGATIVE:
                raise ValueError("Conflicting polarity terms in the CDF acquisition")
            polarity = POSITIVE

        def values(name):
            var = f.variables[name]
            return var.data.astype(float) * getattr(var, "scale_factor", 1) + getattr(
                var, "add_offset", 0
            )

        times = values("scan_acquisition_time")
        if b"min" in getattr(f.variables["scan_acquisition_time"], "units", b"").lower():
            times *= 60
        masses, counts = values("mass_values"), values("intensity_values")
        starts, lengths = f.variables["scan_index"].data, f.variables["point_count"].data
        windows = np.column_stack((values("mass_range_min"), values("mass_range_max")))
        for rt, start, n, window in zip(times, starts, lengths, windows, strict=True):
            region = slice(start, start + n)
            yield rt, (masses[region], counts[region]), window, polarity


def _mzxml_scans(path):
    from pyteomics import mzxml

    # mzXML may declare centroiding once for the run and override it per scan.
    centroided = None
    with path.open("rb") as stream:
        for _, element in ElementTree.iterparse(stream, events=("start",)):
            tag = element.tag.rsplit("}", 1)[-1]
            if tag == "scan":
                break
            if tag == "dataProcessing" and "centroided" in element.attrib:
                centroided = element.get("centroided")

    signs = {"+": POSITIVE, "-": NEGATIVE, "any": None, None: None}
    with mzxml.MzXML(str(path)) as reader:
        for scan in reader:
            if scan["msLevel"] != 1:
                continue
            if scan.get("centroided", centroided) in (False, "0", "false"):
                raise ValueError("Expected centroid MS1 spectra")
            sign = scan.get("polarity")
            if sign not in signs:
                raise ValueError(f"Unknown mzXML scan polarity: {sign}")
            yield (
                float(scan["retentionTime"]) * 60,
                (scan["m/z array"], scan["intensity array"]),
                (scan.get("startMz", scan.get("lowMz")), scan.get("endMz", scan.get("highMz"))),
                signs[sign],
            )


def _mzml_scans(path):
    with pymzml.run.Reader(str(path)) as reader:
        for scan in reader:
            if scan.ms_level != 1:
                continue
            if scan.get("profile spectrum") is not None:
                raise ValueError("Expected centroid MS1 spectra")
            window = (scan.get("scan window lower limit"), scan.get("scan window upper limit"))
            signs = [
                polarity
                for polarity, term in ((POSITIVE, "positive scan"), (NEGATIVE, "negative scan"))
                if scan.get(term) is not None
            ]
            if len(signs) > 1:
                raise ValueError("Conflicting polarity terms on one MS1 scan")
            yield (
                scan.scan_time_in_minutes() * 60,
                (scan.mz, scan.i),
                window if None not in window else DEFAULT_MS1_SCAN_WINDOW,
                signs[0] if signs else None,
            )
