"""Data loaders that return ``torch.Tensor`` objects.

Data files are expected at the paths shipped with the repository under
``notebooks/data/`` and ``notebooks/covid-19/data/``.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch import Tensor

# Repository root is three levels up from this file:
#   src/torchepid/data/loaders.py  ->  <repo>/
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DATA_DIR = _REPO_ROOT / "notebooks" / "data"
_COVID_DIR = _REPO_ROOT / "notebooks" / "covid-19" / "data"


def load_contact_matrix(
    country: str,
    location: str = "all",
    data_dir: Optional[Path] = None,
) -> Tensor:
    """Load a contact matrix from the MUestimates Excel files.

    Parameters
    ----------
    country : str
        Country name as it appears in the Excel sheet names (e.g. ``"Italy"``).
    location : str
        Contact-layer keyword.  One of ``"all"``, ``"home"``, ``"school"``,
        ``"work"``, ``"other"``.  Maps to the corresponding
        ``MUestimates_<layer>_1.xlsx`` file.
    data_dir : Path or None
        Override the default data directory.

    Returns
    -------
    Tensor
        2-D float64 contact matrix.
    """
    base = data_dir or (_DATA_DIR / "contact_matrices")
    layer_map = {
        "all": "all_locations",
        "home": "home",
        "school": "school",
        "work": "work",
        "other": "other_locations",
    }
    layer = layer_map.get(location, location)
    fname = base / f"MUestimates_{layer}_1.xlsx"
    df = pd.read_excel(fname, sheet_name=country, header=0)
    return torch.tensor(df.values.astype(np.float64), dtype=torch.float64)


def load_population(
    country: str,
    data_dir: Optional[Path] = None,
) -> Tensor:
    """Load population counts per age group.

    Parameters
    ----------
    country : str
        Country name matching a CSV file, e.g. ``"Italy"`` →
        ``Italy-2023.csv``.
    data_dir : Path or None
        Override the default data directory.

    Returns
    -------
    Tensor
        1-D int64 tensor of population counts per age group.
    """
    base = data_dir or (_DATA_DIR / "population")
    fname = base / f"{country}-2023.csv"
    df = pd.read_csv(fname)
    return torch.tensor(df["Value"].values, dtype=torch.int64)


def load_covid_deaths(
    country: str = "italy",
    data_dir: Optional[Path] = None,
) -> Tensor:
    """Load COVID-19 death counts.

    Parameters
    ----------
    country : str
        Only ``"italy"`` is currently supported.
    data_dir : Path or None
        Override the default data directory.

    Returns
    -------
    Tensor
        2-D float64 tensor with columns ``[total_deaths, new_cases, tests]``.
    """
    base = data_dir or _COVID_DIR
    fname = base / f"new_covid19_deaths_{country}.csv"
    df = pd.read_csv(fname)
    numeric_cols = ["total_deaths", "new_cases", "tests"]
    return torch.tensor(df[numeric_cols].values, dtype=torch.float64)


def load_google_mobility(
    country: str = "italy",
    data_dir: Optional[Path] = None,
) -> Tensor:
    """Load Google Community Mobility data.

    Parameters
    ----------
    country : str
        Only ``"italy"`` is currently supported.
    data_dir : Path or None
        Override the default data directory.

    Returns
    -------
    Tensor
        2-D float64 tensor with mobility-change columns (6 categories).
    """
    base = data_dir or _COVID_DIR
    country_file_map = {"italy": "2020_IT_Region_Mobility_Report.csv"}
    fname = base / country_file_map[country]
    df = pd.read_csv(fname)
    mobility_cols = [
        "retail_and_recreation_percent_change_from_baseline",
        "grocery_and_pharmacy_percent_change_from_baseline",
        "parks_percent_change_from_baseline",
        "transit_stations_percent_change_from_baseline",
        "workplaces_percent_change_from_baseline",
        "residential_percent_change_from_baseline",
    ]
    return torch.tensor(df[mobility_cols].values, dtype=torch.float64)
