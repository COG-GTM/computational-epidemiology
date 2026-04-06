"""Tests for torchepid.models.network and torchepid.graphs.generators."""

import torch
import pytest

from torchepid.graphs.generators import erdos_renyi, barabasi_albert, watts_strogatz
from torchepid.models.network import (
    SI_network,
    SIS_network,
    SIS_network_vax,
    compute_threshold,
)


# ------------------------------------------------------------------ #
# Graph generator tests                                              #
# ------------------------------------------------------------------ #


class TestErdosRenyi:
    def test_shape(self):
        adj = erdos_renyi(100, 0.1, seed=42)
        assert adj.shape == (100, 100)

    def test_symmetric(self):
        adj = erdos_renyi(50, 0.3, seed=42)
        dense = adj.to_dense()
        assert torch.allclose(dense, dense.t())

    def test_no_self_loops(self):
        adj = erdos_renyi(50, 0.5, seed=42)
        assert adj.to_dense().diag().sum() == 0

    def test_sparse_format(self):
        adj = erdos_renyi(50, 0.1, seed=42)
        assert adj.is_sparse

    def test_approximate_edge_count(self):
        n, p = 500, 0.1
        adj = erdos_renyi(n, p, seed=42)
        num_edges = adj.to_dense().sum().item() / 2  # undirected
        expected = n * (n - 1) / 2 * p
        # Allow generous tolerance for stochastic generation
        assert abs(num_edges - expected) < 4 * (expected ** 0.5)

    def test_zero_probability(self):
        adj = erdos_renyi(20, 0.0, seed=42)
        assert adj.to_dense().sum().item() == 0

    def test_seed_reproducibility(self):
        a1 = erdos_renyi(50, 0.2, seed=123)
        a2 = erdos_renyi(50, 0.2, seed=123)
        assert torch.equal(a1.to_dense(), a2.to_dense())


class TestBarabasiAlbert:
    def test_shape(self):
        adj = barabasi_albert(100, 3, seed=42)
        assert adj.shape == (100, 100)

    def test_symmetric(self):
        adj = barabasi_albert(100, 3, seed=42)
        dense = adj.to_dense()
        assert torch.allclose(dense, dense.t())

    def test_no_self_loops(self):
        adj = barabasi_albert(100, 3, seed=42)
        assert adj.to_dense().diag().sum() == 0

    def test_minimum_degree(self):
        """All nodes added after the initial clique should have degree >= m."""
        m = 3
        adj = barabasi_albert(200, m, seed=42)
        degrees = adj.to_dense().sum(dim=1)
        # Nodes in the initial clique have degree m, new nodes also m
        assert degrees.min().item() >= m

    def test_edge_count(self):
        n, m = 200, 3
        adj = barabasi_albert(n, m, seed=42)
        num_edges = adj.to_dense().sum().item() / 2
        # Expected: m*(m+1)/2 (initial clique) + m*(n-m-1) (new nodes)
        expected = m * (m + 1) / 2 + m * (n - m - 1)
        assert abs(num_edges - expected) < expected * 0.05

    def test_seed_reproducibility(self):
        a1 = barabasi_albert(50, 2, seed=99)
        a2 = barabasi_albert(50, 2, seed=99)
        assert torch.equal(a1.to_dense(), a2.to_dense())


class TestWattsStrogatz:
    def test_shape(self):
        adj = watts_strogatz(100, 4, 0.1, seed=42)
        assert adj.shape == (100, 100)

    def test_symmetric(self):
        adj = watts_strogatz(100, 4, 0.1, seed=42)
        dense = adj.to_dense()
        assert torch.allclose(dense, dense.t())

    def test_no_self_loops(self):
        adj = watts_strogatz(100, 4, 0.1, seed=42)
        assert adj.to_dense().diag().sum() == 0

    def test_no_rewiring_regular(self):
        """With p=0 every node should have exactly k neighbours."""
        n, k = 50, 4
        adj = watts_strogatz(n, k, 0.0, seed=42)
        degrees = adj.to_dense().sum(dim=1)
        assert torch.all(degrees == k)

    def test_edge_count_preserved(self):
        """Rewiring should not change the total number of edges."""
        n, k = 100, 6
        expected_edges = n * k / 2
        adj = watts_strogatz(n, k, 0.3, seed=42)
        actual_edges = adj.to_dense().sum().item() / 2
        assert abs(actual_edges - expected_edges) <= expected_edges * 0.05

    def test_seed_reproducibility(self):
        a1 = watts_strogatz(50, 4, 0.2, seed=77)
        a2 = watts_strogatz(50, 4, 0.2, seed=77)
        assert torch.equal(a1.to_dense(), a2.to_dense())


# ------------------------------------------------------------------ #
# Network model tests                                                #
# ------------------------------------------------------------------ #


class TestSINetwork:
    def test_output_shapes(self):
        adj = erdos_renyi(100, 0.05, seed=0)
        status, steps, inc, S, I = SI_network(adj, beta=0.1, T_final=10, p=0.05, seed=0)
        assert status.shape == (100,)
        assert inc.shape == (len(steps),)
        assert S.shape[0] == len(steps) + 1

    def test_infected_monotonically_increasing(self):
        adj = erdos_renyi(200, 0.05, seed=1)
        _, _, _, S, I = SI_network(adj, beta=0.3, T_final=20, p=0.05, seed=1)
        # In SI model, infected count should never decrease
        diffs = I[1:] - I[:-1]
        assert torch.all(diffs >= 0)

    def test_conservation(self):
        """S + I should always equal N."""
        N = 100
        adj = erdos_renyi(N, 0.1, seed=2)
        _, _, _, S, I = SI_network(adj, beta=0.2, T_final=10, p=0.1, seed=2)
        assert torch.all(S + I == N)

    def test_ensemble_shapes(self):
        adj = erdos_renyi(50, 0.1, seed=3)
        status, steps, inc, S, I = SI_network(
            adj, beta=0.1, T_final=5, p=0.1, n_sims=10, seed=3
        )
        assert status.shape == (10, 50)
        assert inc.shape == (10, len(steps))
        assert S.shape == (10, len(steps) + 1)


class TestSISNetwork:
    def test_output_shapes(self):
        adj = erdos_renyi(100, 0.05, seed=0)
        status, steps, inc, S, I = SIS_network(
            adj, beta=0.1, mu=0.1, T_final=10, p=0.05, seed=0
        )
        assert status.shape == (100,)

    def test_conservation(self):
        """S + I should always equal N in SIS without vaccination."""
        N = 100
        adj = erdos_renyi(N, 0.1, seed=4)
        _, _, _, S, I = SIS_network(
            adj, beta=0.2, mu=0.1, T_final=10, p=0.1, seed=4
        )
        assert torch.all(S + I == N)

    def test_ensemble_shapes(self):
        adj = erdos_renyi(50, 0.1, seed=5)
        status, steps, inc, S, I = SIS_network(
            adj, beta=0.1, mu=0.1, T_final=5, p=0.1, n_sims=8, seed=5
        )
        assert status.shape == (8, 50)
        assert inc.shape[0] == 8


class TestSISNetworkVax:
    def test_output_shapes(self):
        adj = erdos_renyi(100, 0.05, seed=0)
        status, steps, inc, S, I, V = SIS_network_vax(
            adj, beta=0.1, mu=0.1, T_final=5, p=0.05, seed=0
        )
        assert status.shape == (100,)
        assert V.shape[0] == len(steps) + 1

    def test_conservation_with_vax(self):
        """S + I + V should always equal N."""
        from torchepid.models.immunization import random_vaccination

        N = 100
        adj = erdos_renyi(N, 0.1, seed=6)
        _, _, _, S, I, V = SIS_network_vax(
            adj,
            beta=0.2,
            mu=0.1,
            T_final=10,
            p=0.05,
            p_vax=0.2,
            vax_strategy=random_vaccination,
            seed=6,
        )
        assert torch.all(S + I + V == N)


class TestComputeThreshold:
    def test_er_threshold(self):
        """For ER graphs, threshold ~ 1/<k> for large n."""
        n = 5000
        adj = erdos_renyi(n, 0.002, seed=42)
        th = compute_threshold(adj)
        # Should be a positive finite number
        assert 0 < th < 1

    def test_ba_threshold_lower(self):
        """BA graphs should have a lower epidemic threshold than ER with
        similar average degree due to degree heterogeneity."""
        n = 2000
        adj_ba = barabasi_albert(n, 3, seed=42)
        adj_er = erdos_renyi(n, 6.0 / n, seed=42)
        th_ba = compute_threshold(adj_ba)
        th_er = compute_threshold(adj_er)
        # BA should have lower threshold (more heterogeneous)
        assert th_ba < th_er
