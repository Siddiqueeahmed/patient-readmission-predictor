"""
Abstract data loader — delegates to synthetic or MIMIC-IV based on config.yaml.

To swap to real MIMIC-IV data:
  1. Download MIMIC-IV CSVs from https://physionet.org/content/mimiciv/
  2. Set config.yaml:  data.source = "mimic"
  3. Set config.yaml:  data.mimic.path = "<path-to-csv-folder>"
  4. Re-run: python -m src.cli all
"""

from __future__ import annotations

import polars as pl

from src import config as cfg
from src.data.synthetic import generate_synthetic_data


def load_raw() -> pl.DataFrame:
    """Return raw admission DataFrame according to config.yaml data.source."""
    source = cfg.get("data.source", "synthetic")

    if source == "synthetic":
        n = cfg.get("data.synthetic.n_records", 20_000)
        seed = cfg.get("data.synthetic.random_state", 42)
        return generate_synthetic_data(n_records=n, random_state=seed)

    if source == "mimic":
        from src.data.mimic import load_mimic

        mimic_path = cfg.get("data.mimic.path")
        if not mimic_path:
            raise ValueError("config.yaml data.mimic.path must be set when data.source = 'mimic'")
        return load_mimic(mimic_path)

    raise ValueError(f"Unknown data source '{source}'. Choose 'synthetic' or 'mimic'.")
