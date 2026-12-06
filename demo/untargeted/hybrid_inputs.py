"""Retrieve the versioned reference inputs and run the pinned Bioconductor tools."""

import csv
import hashlib
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen
import zlib

REFERENCE = Path(__file__).resolve().parent / "reference"
IMAGE = (
    "quay.io/biocontainers/bioconductor-camera@sha256:"
    "5c7178776233646d8f45895f0c31f13d3046deaa7c7bdc61fd5aa71e0ed968e2"
)


def study_files(directory, pattern):
    """Select only acquisitions named in the checked reference manifest."""
    with (REFERENCE / "hybrid_inputs.csv").open() as stream:
        paths = [directory / row["file"] for row in csv.DictReader(stream)]
    return sorted(p for p in paths if p.match(pattern))


def inputs(directory, fetch=False):
    directory.mkdir(parents=True, exist_ok=True)
    with (REFERENCE / "hybrid_inputs.csv").open() as stream:
        for row in csv.DictReader(stream):
            path = directory / row["file"]
            if path.exists():
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"]:
                        continue
                if not fetch:
                    raise ValueError(f"Input checksum differs for {path}")
            if not fetch:
                raise FileNotFoundError(
                    f"Missing {path}. Use --fetch to retrieve the reference inputs."
                )
            url = row["url"]
            headers = {}
            if row["offset"]:
                start = int(row["offset"])
                end = start + int(row["compressed_size"]) - 1
                url += f"?range={start}-{end}"
                headers["Range"] = f"bytes={start}-{end}"
            with urlopen(Request(url, headers=headers), timeout=180) as response:
                if headers and response.status != 206:
                    raise ValueError("Archive server did not return the requested member range")
                data = response.read()
            if headers:
                data = zlib.decompress(data, -15)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Downloaded checksum differs for {path}")
            with NamedTemporaryFile(dir=directory, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)


def run_r(action, source, output, profile, data_dir, *settings):
    """Mount inputs read-only; expose only the study output directory for writes."""
    source, output, data_dir = (p.resolve() for p in (source, output, data_dir))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        script = Path(tmp) / "hybrid_xcms.R"
        script.write_bytes((REFERENCE / script.name).read_bytes())
        staged = Path(tmp) / output.name
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-v",
            f"{script}:/study.R:ro",
            "-v",
            f"{data_dir}:{data_dir}:ro",
            "-v",
            f"{output.parent}:{output.parent}",
            IMAGE,
            "Rscript",
            "/study.R",
            action,
            str(source),
            str(staged),
            profile,
            *settings,
        ]
        with output.with_suffix(".log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        staged.replace(output)
