"""Integration tests for SparkSimulationRunner with a local Spark session."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from torchepid.distributed.spark_runner import SparkSimulationRunner


class TestSparkSimulationRunner:
    """Tests that can run both locally and on Databricks."""

    def test_basic_run_returns_dict(self, spark, toy_sir_fn):
        """Runner should return a dict keyed by compartment names."""
        runner = SparkSimulationRunner(
            spark_session=spark,
            model_fn=toy_sir_fn,
            model_params={"beta": 0.3, "gamma": 0.1, "N": 1000, "I0": 10, "T": 30},
            n_sims=8,
            partitions=2,
        )
        result = runner.run()

        assert isinstance(result, dict)
        assert "S" in result
        assert "I" in result
        assert "R" in result

    def test_result_shapes(self, spark, toy_sir_fn):
        """Each compartment array should have shape (n_sims, T)."""
        n_sims, T = 12, 40
        runner = SparkSimulationRunner(
            spark_session=spark,
            model_fn=toy_sir_fn,
            model_params={"beta": 0.3, "gamma": 0.1, "N": 1000, "I0": 10, "T": T},
            n_sims=n_sims,
            partitions=2,
        )
        result = runner.run()

        for key in ("S", "I", "R"):
            assert result[key].shape == (n_sims, T), f"{key} shape mismatch"

    def test_conservation(self, spark, toy_sir_fn):
        """S + I + R should equal N at every time step."""
        N = 500
        runner = SparkSimulationRunner(
            spark_session=spark,
            model_fn=toy_sir_fn,
            model_params={"beta": 0.3, "gamma": 0.1, "N": N, "I0": 5, "T": 20},
            n_sims=4,
            partitions=2,
        )
        result = runner.run()
        totals = result["S"] + result["I"] + result["R"]
        np.testing.assert_array_equal(totals, N)

    def test_return_dataframe(self, spark, toy_sir_fn):
        """``return_dataframe=True`` should yield a pandas DataFrame."""
        runner = SparkSimulationRunner(
            spark_session=spark,
            model_fn=toy_sir_fn,
            model_params={"beta": 0.3, "gamma": 0.1, "N": 1000, "I0": 10, "T": 20},
            n_sims=4,
            partitions=2,
        )
        df = runner.run(return_dataframe=True)

        assert isinstance(df, pd.DataFrame)
        assert "sim_id" in df.columns
        assert "time_step" in df.columns
        assert len(df) == 4 * 20  # n_sims × T

    def test_variable_params(self, spark, toy_sir_fn):
        """Per-simulation variable parameters should be respected."""
        n_sims = 4
        runner = SparkSimulationRunner(
            spark_session=spark,
            model_fn=toy_sir_fn,
            model_params={"gamma": 0.1, "N": 1000, "I0": 10, "T": 20},
            n_sims=n_sims,
            partitions=2,
        )
        betas = [0.1, 0.2, 0.3, 0.4]
        result = runner.run(variable_params={"beta": betas})

        assert result["S"].shape[0] == n_sims

    def test_ensemble_summary(self, spark, toy_sir_fn):
        """``run_ensemble_summary`` should return quantile DataFrames."""
        runner = SparkSimulationRunner(
            spark_session=spark,
            model_fn=toy_sir_fn,
            model_params={"beta": 0.3, "gamma": 0.1, "N": 1000, "I0": 10, "T": 20},
            n_sims=8,
            partitions=2,
        )
        summaries = runner.run_ensemble_summary()

        assert isinstance(summaries, dict)
        for key in ("S", "I", "R"):
            assert key in summaries
            assert isinstance(summaries[key], pd.DataFrame)
            assert "0.5" in summaries[key].columns
            assert "mean" in summaries[key].columns
