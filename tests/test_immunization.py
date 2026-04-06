"""Tests for torchepid.models.immunization."""

import torch
import pytest

from torchepid.graphs.generators import barabasi_albert, erdos_renyi
from torchepid.models.immunization import (
    random_vaccination,
    targeted_vaccination,
    friendship_paradox_vaccination,
)
from torchepid.models.network import SIS_network_vax


class TestRandomVaccination:
    def test_correct_count(self):
        N = 200
        status = torch.zeros(N, dtype=torch.long)
        adj = erdos_renyi(N, 0.05, seed=42)
        result = random_vaccination(status.clone(), 0.2, adj)
        n_vax = (result == 2).sum().item()
        assert n_vax == int(0.2 * N)

    def test_no_vaccination_at_zero(self):
        N = 100
        status = torch.zeros(N, dtype=torch.long)
        adj = erdos_renyi(N, 0.05, seed=42)
        result = random_vaccination(status.clone(), 0.0, adj)
        assert (result == 2).sum().item() == 0

    def test_batch_dimension(self):
        N = 100
        n_sims = 5
        status = torch.zeros(n_sims, N, dtype=torch.long)
        adj = erdos_renyi(N, 0.05, seed=42)
        result = random_vaccination(status.clone(), 0.1, adj)
        assert result.shape == (n_sims, N)
        for s in range(n_sims):
            n_vax = (result[s] == 2).sum().item()
            assert n_vax == int(0.1 * N)


class TestTargetedVaccination:
    def test_correct_count(self):
        N = 200
        status = torch.zeros(N, dtype=torch.long)
        adj = barabasi_albert(N, 3, seed=42)
        result = targeted_vaccination(status.clone(), 0.1, adj)
        n_vax = (result == 2).sum().item()
        assert n_vax == int(0.1 * N)

    def test_vaccinates_high_degree_nodes(self):
        """Targeted vaccination should preferentially vaccinate hubs."""
        N = 200
        adj = barabasi_albert(N, 3, seed=42)
        degrees = torch.sparse.sum(adj, dim=1).to_dense()

        status = torch.zeros(N, dtype=torch.long)
        result = targeted_vaccination(status.clone(), 0.1, adj)
        vaccinated_idx = (result == 2).nonzero(as_tuple=True)[0]
        avg_vax_degree = degrees[vaccinated_idx].mean().item()
        avg_all_degree = degrees.mean().item()
        # Vaccinated nodes should have higher average degree
        assert avg_vax_degree > avg_all_degree

    def test_batch_dimension(self):
        N = 100
        n_sims = 3
        status = torch.zeros(n_sims, N, dtype=torch.long)
        adj = barabasi_albert(N, 3, seed=42)
        result = targeted_vaccination(status.clone(), 0.2, adj)
        assert result.shape == (n_sims, N)


class TestFriendshipParadoxVaccination:
    def test_produces_vaccinations(self):
        N = 200
        status = torch.zeros(N, dtype=torch.long)
        adj = barabasi_albert(N, 3, seed=42)
        result = friendship_paradox_vaccination(status.clone(), 0.2, adj)
        n_vax = (result == 2).sum().item()
        # Should vaccinate at least some nodes (may be < n_vax due to
        # duplicates and isolated probes)
        assert n_vax > 0

    def test_biases_toward_hubs(self):
        """Friendship paradox should bias vaccination toward high-degree nodes
        compared to random vaccination (on average over many trials)."""
        N = 500
        adj = barabasi_albert(N, 3, seed=42)
        degrees = torch.sparse.sum(adj, dim=1).to_dense()

        fp_degrees = []
        rnd_degrees = []
        for trial in range(20):
            torch.manual_seed(trial)
            status_fp = torch.zeros(N, dtype=torch.long)
            res_fp = friendship_paradox_vaccination(status_fp, 0.1, adj)
            vax_fp = (res_fp == 2).nonzero(as_tuple=True)[0]
            if vax_fp.numel() > 0:
                fp_degrees.append(degrees[vax_fp].mean().item())

            torch.manual_seed(trial + 1000)
            status_rnd = torch.zeros(N, dtype=torch.long)
            res_rnd = random_vaccination(status_rnd, 0.1, adj)
            vax_rnd = (res_rnd == 2).nonzero(as_tuple=True)[0]
            if vax_rnd.numel() > 0:
                rnd_degrees.append(degrees[vax_rnd].mean().item())

        avg_fp = sum(fp_degrees) / len(fp_degrees) if fp_degrees else 0
        avg_rnd = sum(rnd_degrees) / len(rnd_degrees) if rnd_degrees else 0
        assert avg_fp > avg_rnd

    def test_batch_dimension(self):
        N = 100
        n_sims = 3
        status = torch.zeros(n_sims, N, dtype=torch.long)
        adj = barabasi_albert(N, 3, seed=42)
        result = friendship_paradox_vaccination(status.clone(), 0.1, adj)
        assert result.shape == (n_sims, N)


class TestImmunizationReducesPrevalence:
    """Integration test: vaccination strategies should reduce final infected
    count compared to no vaccination."""

    def test_targeted_reduces_infection(self):
        N = 500
        adj = barabasi_albert(N, 3, seed=42)

        # Without vaccination
        _, _, _, _, I_no_vax = SIS_network_vax(
            adj, beta=0.15, mu=0.1, T_final=30, p=0.05,
            p_vax=0.0, seed=10,
        )[:5]

        # With targeted vaccination
        _, _, _, _, I_vax, _ = SIS_network_vax(
            adj, beta=0.15, mu=0.1, T_final=30, p=0.05,
            p_vax=0.3, vax_strategy=targeted_vaccination, seed=10,
        )

        # Vaccination should reduce the peak or final infection count
        assert I_vax[-1] <= I_no_vax[-1] + N * 0.05  # allow small stochastic margin
