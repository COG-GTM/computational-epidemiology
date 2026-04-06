"""Integration tests for SparkDataLoader with local fallback paths."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import pytest

from torchepid.distributed.data_io import SparkDataLoader


class TestSparkDataLoaderLocal:
    """Tests using the repo's bundled CSV / NPZ data (no DBFS)."""

    def test_load_contact_matrix(self, spark, repo_data_dir):
        loader = SparkDataLoader(spark, local_data_dir=repo_data_dir)
        C = loader.load_contact_matrix(country="italy")

        assert isinstance(C, np.ndarray)
        assert C.ndim == 2
        assert C.shape[0] == C.shape[1]  # square
        assert C.shape[0] == 16  # 16 age groups in the Italy matrix

    def test_load_population(self, spark, repo_data_dir):
        loader = SparkDataLoader(spark, local_data_dir=repo_data_dir)
        pop = loader.load_population(country="italy")

        assert isinstance(pop, np.ndarray)
        assert pop.ndim == 1
        assert len(pop) == 16
        assert pop.sum() > 0

    def test_load_covid_deaths(self, spark, repo_data_dir):
        loader = SparkDataLoader(spark, local_data_dir=repo_data_dir)
        df = loader.load_covid_deaths(country="italy")

        assert isinstance(df, pd.DataFrame)
        assert "date" in df.columns
        # The CSV may use 'new_deaths' or 'total_deaths' depending on the data source
        assert "total_deaths" in df.columns or "new_deaths" in df.columns
        assert len(df) > 0

    def test_load_google_mobility(self, spark, repo_data_dir):
        loader = SparkDataLoader(spark, local_data_dir=repo_data_dir)
        df = loader.load_google_mobility(country="italy")

        assert isinstance(df, pd.DataFrame)
        assert "date" in df.columns
        assert len(df) > 0

    def test_missing_country_raises(self, spark, repo_data_dir):
        loader = SparkDataLoader(spark, local_data_dir=repo_data_dir)
        with pytest.raises(FileNotFoundError):
            loader.load_contact_matrix(country="narnia")

    def test_missing_population_raises(self, spark, repo_data_dir):
        loader = SparkDataLoader(spark, local_data_dir=repo_data_dir)
        with pytest.raises(FileNotFoundError):
            loader.load_population(country="narnia")
