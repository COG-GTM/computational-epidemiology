"""Tests for torchepid.models.temporal."""

import torch
import pytest

from torchepid.models.temporal import (
    sample_activity,
    get_adn_network,
    simulate_sir_adn,
)


class TestSampleActivity:
    def test_output_shape(self):
        a = sample_activity(1e-3, 2.1, n=1000, seed=42)
        assert a.shape == (1000,)

    def test_lower_bound(self):
        """All sampled activities should be >= eps."""
        a = sample_activity(1e-3, 2.1, n=10000, seed=42)
        assert a.min().item() >= 1e-3

    def test_upper_bound(self):
        """Activities should be <= 1 (probability)."""
        a = sample_activity(1e-3, 2.1, n=10000, seed=42)
        assert a.max().item() <= 1.0 + 1e-6

    def test_seed_reproducibility(self):
        a1 = sample_activity(1e-3, 2.1, n=100, seed=99)
        a2 = sample_activity(1e-3, 2.1, n=100, seed=99)
        assert torch.equal(a1, a2)

    def test_scalar(self):
        a = sample_activity(1e-3, 2.1, n=1, seed=42)
        assert a.shape == (1,)


class TestGetAdnNetwork:
    def test_returns_list_of_sparse(self):
        adjs = get_adn_network(T=5, N=100, eps=1e-3, alpha=2.1, m=3, seed=42)
        assert len(adjs) == 5
        for adj in adjs:
            assert adj.is_sparse
            assert adj.shape == (100, 100)

    def test_symmetric(self):
        adjs = get_adn_network(T=3, N=50, eps=1e-3, alpha=2.1, m=2, seed=42)
        for adj in adjs:
            dense = adj.to_dense()
            assert torch.allclose(dense, dense.t())

    def test_no_self_loops(self):
        adjs = get_adn_network(T=3, N=50, eps=1e-3, alpha=2.1, m=2, seed=42)
        for adj in adjs:
            assert adj.to_dense().diag().sum() == 0

    def test_varying_structure(self):
        """Different time-steps should (usually) have different edges."""
        adjs = get_adn_network(T=5, N=200, eps=1e-2, alpha=2.1, m=3, seed=42)
        # Compare first two step adjacencies - should almost certainly differ
        d0 = adjs[0].to_dense()
        d1 = adjs[1].to_dense()
        assert not torch.equal(d0, d1)


class TestSimulateSirAdn:
    def test_output_shapes(self):
        inc, comp = simulate_sir_adn(
            N=100, i0=0.05, T=20, eps=1e-3, alpha=2.1,
            m=2, beta=0.3, mu=0.05, seed=42,
        )
        assert inc.shape == (20,)
        assert comp.shape == (21, 3)

    def test_conservation(self):
        """S + I + R should equal N at every step."""
        N = 200
        inc, comp = simulate_sir_adn(
            N=N, i0=0.05, T=30, eps=1e-3, alpha=2.1,
            m=2, beta=0.3, mu=0.05, seed=42,
        )
        totals = comp.sum(dim=-1)  # (T+1,)
        assert torch.all(totals == N)

    def test_recovered_monotonically_increasing(self):
        """In SIR, recovered count should never decrease."""
        inc, comp = simulate_sir_adn(
            N=200, i0=0.05, T=30, eps=1e-3, alpha=2.1,
            m=2, beta=0.3, mu=0.1, seed=42,
        )
        R = comp[:, 2]
        diffs = R[1:] - R[:-1]
        assert torch.all(diffs >= 0)

    def test_ensemble_shapes(self):
        inc, comp = simulate_sir_adn(
            N=50, i0=0.1, T=10, eps=1e-3, alpha=2.1,
            m=2, beta=0.3, mu=0.1, n_sims=5, seed=42,
        )
        assert inc.shape == (5, 10)
        assert comp.shape == (5, 11, 3)

    def test_ensemble_conservation(self):
        """S + I + R = N for each sim in ensemble."""
        N = 50
        inc, comp = simulate_sir_adn(
            N=N, i0=0.1, T=10, eps=1e-3, alpha=2.1,
            m=2, beta=0.3, mu=0.1, n_sims=5, seed=42,
        )
        totals = comp.sum(dim=-1)  # (5, 11)
        assert torch.all(totals == N)
