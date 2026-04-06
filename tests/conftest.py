"""Shared fixtures for torchepid distributed tests."""

from __future__ import annotations

import os
import pytest
import numpy as np


@pytest.fixture(scope="session")
def spark():
    """Create a local Spark session shared across all tests."""
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder
        .master("local[*]")
        .appName("torchepid-tests")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


# ------------------------------------------------------------------
# Toy SIR model used for testing
# ------------------------------------------------------------------

def _toy_sir(beta: float = 0.3, gamma: float = 0.1, N: int = 1000,
             I0: int = 10, T: int = 50, **_kwargs) -> dict:
    """A trivial stochastic SIR model for unit-testing purposes."""
    S = np.zeros(T)
    I = np.zeros(T)
    R = np.zeros(T)
    S[0], I[0], R[0] = N - I0, I0, 0

    for t in range(1, T):
        new_infections = np.random.binomial(int(S[t - 1]), beta * I[t - 1] / N)
        new_recoveries = np.random.binomial(int(I[t - 1]), gamma)
        S[t] = S[t - 1] - new_infections
        I[t] = I[t - 1] + new_infections - new_recoveries
        R[t] = R[t - 1] + new_recoveries

    return {"S": S, "I": I, "R": R}


@pytest.fixture()
def toy_sir_fn():
    """Return the toy SIR model function."""
    return _toy_sir


@pytest.fixture()
def repo_data_dir():
    """Path to the COVID-19 data directory shipped with the repository."""
    d = os.path.join(
        os.path.dirname(__file__), os.pardir,
        "notebooks", "covid-19", "data",
    )
    return os.path.abspath(d)
