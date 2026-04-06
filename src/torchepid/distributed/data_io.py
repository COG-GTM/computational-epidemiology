"""Spark-native data loading for epidemiological datasets.

Supports local CSV / NPZ files, DBFS paths, and Delta Lake tables so
that the same loader works on a laptop (local Spark) and on Databricks.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default path to bundled data shipped with the repository.
_REPO_DATA_DIR = os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, os.pardir,
    "notebooks", "covid-19", "data",
)


class SparkDataLoader:
    """Load epidemiological data from Spark-compatible sources.

    The loader transparently falls back to local filesystem reads when
    DBFS or Delta tables are not available (e.g. running tests on a
    laptop with ``SparkSession.builder.master("local[*]")``).

    Parameters
    ----------
    spark_session:
        Active ``SparkSession``.
    base_path:
        Root path for data files.  Use ``dbfs:/torchepid/data`` on
        Databricks or a local directory for development.
    local_data_dir:
        Path to local CSV / NPZ data shipped with the repo.  Defaults to
        ``notebooks/covid-19/data/`` relative to the package root.
    """

    def __init__(
        self,
        spark_session: Any,
        base_path: str = "dbfs:/torchepid/data",
        local_data_dir: Optional[str] = None,
    ) -> None:
        self.spark = spark_session
        self.base_path = base_path
        self.local_data_dir = (
            os.path.abspath(local_data_dir) if local_data_dir else os.path.abspath(_REPO_DATA_DIR)
        )

    # ------------------------------------------------------------------
    # Contact matrix
    # ------------------------------------------------------------------

    def load_contact_matrix(
        self,
        country: str = "italy",
        location: str = "all",
    ) -> np.ndarray:
        """Load a contact matrix and return it as a NumPy array.

        Parameters
        ----------
        country:
            Country identifier (currently ``"italy"`` is shipped).
        location:
            Contact setting – ``"all"``, ``"home"``, ``"work"``, etc.

        Returns
        -------
        np.ndarray
            Square contact matrix (age-group × age-group).
        """
        # Try Delta table first
        delta_table = f"{self.base_path}/contact_matrices/{country}/{location}"
        if self._delta_table_exists(delta_table):
            df = self.spark.read.format("delta").load(delta_table).toPandas()
            return df.values.astype(np.float64)

        # Fallback to local .npz
        npz_path = os.path.join(self.local_data_dir, f"contact_matrix_{country}.npz")
        if os.path.isfile(npz_path):
            data = np.load(npz_path)
            # The original Italy NPZ stores the matrix under "arr_0"
            key = list(data.keys())[0]
            logger.info("Loaded contact matrix from local file: %s (key=%s)", npz_path, key)
            return data[key].astype(np.float64)

        raise FileNotFoundError(
            f"Contact matrix not found for country={country!r}, location={location!r}. "
            f"Checked Delta path '{delta_table}' and local path '{npz_path}'."
        )

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def load_population(self, country: str = "italy") -> np.ndarray:
        """Load population-by-age-group data and return a 1-D NumPy array.

        Parameters
        ----------
        country:
            Country identifier.

        Returns
        -------
        np.ndarray
            Population counts per age group.
        """
        delta_table = f"{self.base_path}/population/{country}"
        if self._delta_table_exists(delta_table):
            df = self.spark.read.format("delta").load(delta_table).toPandas()
            return df.iloc[:, -1].values.astype(np.float64)

        csv_path = os.path.join(self.local_data_dir, f"pop_ita.csv")
        if country == "italy" and os.path.isfile(csv_path):
            df = pd.read_csv(csv_path)
            logger.info("Loaded population from local CSV: %s", csv_path)
            return df["Value"].values.astype(np.float64)

        raise FileNotFoundError(
            f"Population data not found for country={country!r}. "
            f"Checked Delta '{delta_table}' and local '{csv_path}'."
        )

    # ------------------------------------------------------------------
    # COVID-19 deaths
    # ------------------------------------------------------------------

    def load_covid_deaths(self, country: str = "italy") -> pd.DataFrame:
        """Load COVID-19 death time-series data.

        Returns
        -------
        DataFrame
            Columns include at least ``date`` and ``total_deaths``.
            Callers should derive ``new_deaths`` via
            ``df["new_deaths"] = df["total_deaths"].diff()`` if needed.
        """
        delta_table = f"{self.base_path}/covid_deaths/{country}"
        if self._delta_table_exists(delta_table):
            return self.spark.read.format("delta").load(delta_table).toPandas()

        csv_path = os.path.join(self.local_data_dir, "new_covid19_deaths_italy.csv")
        if country == "italy" and os.path.isfile(csv_path):
            df = pd.read_csv(csv_path, parse_dates=["date"])
            logger.info("Loaded COVID deaths from local CSV: %s", csv_path)
            return df

        raise FileNotFoundError(
            f"COVID death data not found for country={country!r}."
        )

    # ------------------------------------------------------------------
    # Google Mobility
    # ------------------------------------------------------------------

    def load_google_mobility(self, country: str = "italy") -> pd.DataFrame:
        """Load Google Mobility Report data.

        Returns
        -------
        DataFrame
            Mobility report with a ``date`` column and various mobility
            category columns.
        """
        delta_table = f"{self.base_path}/google_mobility/{country}"
        if self._delta_table_exists(delta_table):
            return self.spark.read.format("delta").load(delta_table).toPandas()

        csv_path = os.path.join(self.local_data_dir, "2020_IT_Region_Mobility_Report.csv")
        if country == "italy" and os.path.isfile(csv_path):
            df = pd.read_csv(csv_path, parse_dates=["date"])
            logger.info("Loaded Google Mobility from local CSV: %s", csv_path)
            return df

        raise FileNotFoundError(
            f"Google Mobility data not found for country={country!r}."
        )

    # ------------------------------------------------------------------
    # Upload helper
    # ------------------------------------------------------------------

    def upload_local_data(self, local_data_dir: Optional[str] = None) -> None:
        """Upload local CSV / NPZ data to DBFS for distributed access.

        This is a convenience method for bootstrapping a Databricks
        workspace.  It reads every CSV and NPZ file under
        *local_data_dir* and writes them to ``self.base_path`` as Delta
        tables (CSV) or copies (NPZ).

        Parameters
        ----------
        local_data_dir:
            Directory containing source files.  Defaults to the
            repository's ``notebooks/covid-19/data/`` directory.
        """
        src_dir = local_data_dir or self.local_data_dir
        if not os.path.isdir(src_dir):
            raise FileNotFoundError(f"Local data directory not found: {src_dir}")

        for fname in os.listdir(src_dir):
            fpath = os.path.join(src_dir, fname)
            if fname.endswith(".csv"):
                dest = f"{self.base_path}/{os.path.splitext(fname)[0]}"
                logger.info("Uploading %s → %s (Delta)", fpath, dest)
                sdf = self.spark.read.csv(fpath, header=True, inferSchema=True)
                sdf.write.format("delta").mode("overwrite").save(dest)
            elif fname.endswith(".npz"):
                # NPZ files are binary – copy to DBFS as-is
                dbfs_dest = self.base_path.replace("dbfs:", "/dbfs") + f"/{fname}"
                logger.info("Copying %s → %s", fpath, dbfs_dest)
                try:
                    os.makedirs(os.path.dirname(dbfs_dest), exist_ok=True)
                    import shutil
                    shutil.copy2(fpath, dbfs_dest)
                except OSError as exc:
                    logger.warning(
                        "Could not copy %s to DBFS path %s: %s. "
                        "Upload manually via the Databricks UI.",
                        fpath, dbfs_dest, exc,
                    )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _delta_table_exists(self, path: str) -> bool:
        """Return ``True`` if a Delta table exists at *path*."""
        try:
            self.spark.read.format("delta").load(path)
            return True
        except Exception:
            return False
