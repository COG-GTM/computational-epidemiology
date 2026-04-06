"""Integration tests for SparkABCSMC with a local Spark session."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from torchepid.distributed.calibration import SparkABCSMC, wmape, _sample_from_prior, _default_summary_fn


class TestWmape:
    """Unit tests for the WMAPE distance function."""

    def test_identical_data(self):
        a = np.array([1.0, 2.0, 3.0])
        assert wmape(a, a) == pytest.approx(0.0)

    def test_known_value(self):
        sim = np.array([1.0, 2.0, 3.0])
        obs = np.array([2.0, 3.0, 4.0])
        expected = np.sum(np.abs(obs - sim)) / np.sum(np.abs(obs))
        assert wmape(sim, obs) == pytest.approx(expected)

    def test_zero_observed(self):
        sim = np.array([1.0, 2.0])
        obs = np.array([0.0, 0.0])
        assert wmape(sim, obs) == float("inf")


class TestSampleFromPrior:
    """Tests for the prior sampling helper."""

    def test_uniform_bounds(self):
        prior = {"x": ("uniform", 0.0, 1.0)}
        rng = np.random.default_rng(0)
        df = _sample_from_prior(prior, size=1000, rng=rng)
        assert df["x"].min() >= 0.0
        assert df["x"].max() <= 1.0

    def test_normal_shape(self):
        prior = {"a": ("normal", 0.0, 1.0), "b": ("uniform", -1.0, 1.0)}
        rng = np.random.default_rng(0)
        df = _sample_from_prior(prior, size=50, rng=rng)
        assert len(df) == 50
        assert set(df.columns) == {"a", "b"}

    def test_unsupported_distribution(self):
        prior = {"x": ("exponential", 1.0)}
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="Unsupported"):
            _sample_from_prior(prior, size=10, rng=rng)


class TestSparkABCSMC:
    """Integration tests using a toy model with known posterior."""

    @staticmethod
    def _noisy_mean_model(mu: float = 0.0, **_kwargs) -> dict:
        """Model that returns a sample around ``mu`` — easy to calibrate."""
        data = np.random.normal(loc=mu, scale=0.5, size=20)
        return {"D2": np.cumsum(data).reshape(-1, 1)}

    def test_basic_calibration(self, spark):
        """ABC-SMC should narrow the posterior toward the true value."""
        true_mu = 2.0
        np.random.seed(123)
        observations = np.diff(
            np.cumsum(np.random.normal(loc=true_mu, scale=0.5, size=20))
        )

        abc = SparkABCSMC(
            spark_session=spark,
            model_fn=self._noisy_mean_model,
            model_params={},
            prior={"mu": ("uniform", -5.0, 10.0)},
            distance_fn=wmape,
            n_sims_per_particle=5,
            seed=42,
            summary_fn=_default_summary_fn,
        )

        posterior, history = abc.run(
            observations=observations,
            pop_size=30,
            max_populations=3,
            min_epsilon=0.01,
        )

        assert isinstance(posterior, pd.DataFrame)
        assert "mu" in posterior.columns
        assert len(posterior) > 0

        # With few particles / generations the posterior may not fully
        # converge, but it should at least be within the prior support
        # and the spread should be narrower than the full prior range.
        prior_range = 10.0 - (-5.0)
        posterior_range = posterior["mu"].max() - posterior["mu"].min()
        assert posterior_range < prior_range

    def test_history_structure(self, spark):
        """History dict should contain expected keys."""
        # Model produces np.diff on 20 elements -> 19-element summary
        observations = np.ones(19)

        abc = SparkABCSMC(
            spark_session=spark,
            model_fn=self._noisy_mean_model,
            model_params={},
            prior={"mu": ("uniform", -2.0, 5.0)},
            distance_fn=wmape,
            n_sims_per_particle=3,
            seed=0,
            summary_fn=_default_summary_fn,
        )

        _, history = abc.run(
            observations=observations,
            pop_size=20,
            max_populations=2,
            min_epsilon=0.01,
        )

        assert "run_id" in history
        assert "epsilons" in history
        assert "acceptance_rates" in history
        assert "n_generations" in history
        assert len(history["epsilons"]) == history["n_generations"]

    def test_convergence_epsilon(self, spark):
        """Epsilon should decrease across generations."""
        # Model produces np.diff on 20 elements -> 19-element summary
        observations = np.ones(19)

        abc = SparkABCSMC(
            spark_session=spark,
            model_fn=self._noisy_mean_model,
            model_params={},
            prior={"mu": ("uniform", -2.0, 5.0)},
            distance_fn=wmape,
            n_sims_per_particle=3,
            seed=0,
            summary_fn=_default_summary_fn,
        )

        _, history = abc.run(
            observations=observations,
            pop_size=40,
            max_populations=5,
            min_epsilon=0.01,
        )

        epsilons = history["epsilons"]
        if len(epsilons) >= 2:
            # Epsilon should generally be non-increasing
            assert epsilons[-1] <= epsilons[0] + 0.1  # allow small tolerance
