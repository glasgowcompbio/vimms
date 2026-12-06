"""Recorded centroid MS1 spectra on their original acquisition schedule."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymzml
from scipy.io import netcdf_file

from vimms.Common import DEFAULT_MS1_SCAN_WINDOW, NEGATIVE, POSITIVE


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
            if m.ndim != 1 or y.shape != m.shape or np.any(np.diff(m) < 0):
                raise ValueError("Expected sorted centroid masses with one intensity per mass")
            if not np.isfinite(m).all() or not np.isfinite(y).all() or np.any(y < 0):
                raise ValueError("Invalid centroid values")

    @classmethod
    def read(cls, path, polarity=None):
        """Read a centroid mzML, mzXML or ANDI-MS CDF acquisition. CDF can omit polarity."""
        path = Path(path)
        if path.suffix.lower() == ".cdf":
            with netcdf_file(path, mmap=False) as f:
                if b"profile" in getattr(f, "experiment_type", b"").lower():
                    raise ValueError("Expected centroid MS1 spectra")
                recorded = getattr(f, "test_ionization_polarity", b"").lower()
                if b"negative" in recorded or b"positive" in recorded:
                    actual = NEGATIVE if b"negative" in recorded else POSITIVE
                    if polarity not in (None, actual):
                        raise ValueError("Polarity differs from the source acquisition")
                    polarity = actual

                def values(name):
                    var = f.variables[name]
                    return var.data.astype(float) * getattr(var, "scale_factor", 1) + getattr(
                        var, "add_offset", 0
                    )

                rts = values("scan_acquisition_time")
                if b"min" in getattr(f.variables["scan_acquisition_time"], "units", b"").lower():
                    rts *= 60
                mass, counts = values("mass_values"), values("intensity_values")
                starts = f.variables["scan_index"].data
                lengths = f.variables["point_count"].data
                spectra = [(mass[i: i + n], counts[i: i + n]) for i, n in zip(starts, lengths)]
                windows = np.column_stack((values("mass_range_min"), values("mass_range_max")))
                return cls(rts, spectra, windows, polarity or POSITIVE)
        if path.suffix.lower() == ".mzxml":
            from pyteomics import mzxml

            with mzxml.MzXML(str(path)) as reader:
                rows = []
                for s in reader:
                    if s["msLevel"] != 1:
                        continue
                    if "centroided" in s and not s["centroided"]:
                        raise ValueError("Expected centroid MS1 spectra")
                    rows.append(
                        (
                            float(s["retentionTime"]) * 60,
                            (s["m/z array"], s["intensity array"]),
                            (s.get("startMz", s.get("lowMz")), s.get("endMz", s.get("highMz"))),
                            NEGATIVE if s["polarity"] == "-" else POSITIVE,
                        )
                    )
        elif path.suffix.lower() == ".mzml":
            rows = []
            with pymzml.run.Reader(str(path)) as reader:
                for s in reader:
                    if s.ms_level != 1:
                        continue
                    if s.get("profile spectrum") is not None:
                        raise ValueError("Expected centroid MS1 spectra")
                    window = (s.get("scan window lower limit"), s.get("scan window upper limit"))
                    rows.append(
                        (
                            s.scan_time_in_minutes() * 60,
                            (s.mz, s.i),
                            window if None not in window else DEFAULT_MS1_SCAN_WINDOW,
                            NEGATIVE if s.get("negative scan") is not None else POSITIVE,
                        )
                    )
        else:
            raise ValueError(f"Unsupported acquisition format: {path.suffix}")
        if not rows:
            raise ValueError("No MS1 scans")
        times, spectra, windows, polarities = zip(*rows)
        if len(set(polarities)) != 1 or polarity not in (None, polarities[0]):
            raise ValueError("Expected a single matching acquisition polarity")
        return cls(times, spectra, windows, polarities[0])

    def window(self, start, end):
        lo, hi = self.times.searchsorted(start), self.times.searchsorted(end, side="right")
        return MeasuredMatrix(
            self.times[lo:hi], self.spectra[lo:hi], self.windows[lo:hi], self.polarity
        )

    def with_spectra(self, spectra):
        return MeasuredMatrix(self.times, spectra, self.windows, self.polarity)

    def empty(self):
        """Keep the scan schedule and windows for a chemicals-only acquisition."""
        return self.with_spectra([(np.array([]), np.array([]))] * len(self.times))

    def mix(self, index, added_mz, added_intensity, ppm):
        """Merge unresolved additions with their nearest recorded centroid, conserving counts."""
        mz, intensity = self.spectra[index]
        if not len(added_mz):
            return mz, intensity
        # Coalesce unresolved simulated ions before adding them to the measured centroids.
        order = np.argsort(added_mz, kind="stable")
        masses, heights = [], []
        for m, y in zip(np.asarray(added_mz)[order], np.asarray(added_intensity)[order]):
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
        return np.r_[mass_out, extra_mass], np.r_[counts_out, extra_counts]
