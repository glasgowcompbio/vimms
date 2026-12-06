"""Opt-in dialysate sensitivity sweep using the same paired-cohort implementation."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from loguru import logger
import pandas as pd

from .hybrid_inputs import inputs, study_files
from .hybrid_study import DESIGNS, analyse_cohort, cohort


def run_grid(data, reference, out):
    inputs(data)
    sources = study_files(data, "*nospike*.mzXML")
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed, response, spacing, variable in product(
        range(101, 106), [0.5, 1, 2], [0, 0.5, 1, 2], [False, True]
    ):
        name = f"s{seed}-r{response}-w{spacing}-{'variable' if variable else 'fixed'}"
        design = replace(
            DESIGNS[0],
            name=name,
            seed=seed,
            response=response,
            separation=spacing,
            variable_adduct=variable,
        )
        scores = out / f"{name}.csv"
        if not scores.exists():
            with TemporaryDirectory(dir=out) as tmp:
                cell = Path(tmp)
                cohort(design, sources, reference / "bounds", cell)
                analyse_cohort(cell, design, data)
                (cell / "scores.csv").replace(scores)
        results.append(
            pd.read_csv(scores).assign(
                seed=seed, response=response, spacing=spacing, variable_adduct=variable
            )
        )
    pd.concat(results, ignore_index=True).to_csv(out / "grid.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logger.disable("vimms")
    run_grid(args.data_dir.resolve(), args.reference_dir.resolve(), args.output_dir.resolve())
