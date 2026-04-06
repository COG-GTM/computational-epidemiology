"""Tests for torchepid.models.age_structured."""

import numpy as np
import torch
import pytest

from torchepid.models.age_structured import (
    get_beta,
    stochastic_seirD_age_structure,
    EpiModel,
)


# ── get_beta ─────────────────────────────────────────────────────────────────

class TestGetBeta:
    def test_basic(self):
        C = torch.eye(4, dtype=torch.float64) * 5.0
        Nk = torch.tensor([1000.0, 1000.0, 1000.0, 1000.0], dtype=torch.float64)
        beta = get_beta(R0=2.0, mu=0.1, Nk=Nk, C=C)
        assert isinstance(beta, float)
        assert beta > 0

    def test_returns_correct_R0(self):
        """Verify that beta computed from R0 reconstructs the same R0."""
        C = torch.rand(4, 4, dtype=torch.float64) + 0.1
        Nk = torch.tensor([2500.0, 3000.0, 3500.0, 1000.0], dtype=torch.float64)
        target_R0 = 2.5
        mu = 0.2
        beta = get_beta(R0=target_R0, mu=mu, Nk=Nk, C=C)

        # Reconstruct R0
        nage = C.shape[0]
        C_weighted = C.clone()
        for i in range(nage):
            for j in range(nage):
                C_weighted[i, j] = C[i, j] * Nk[i] / Nk[j]
        rho = torch.linalg.eig(C_weighted).eigenvalues.real.max().item()
        reconstructed_R0 = beta * rho / mu
        np.testing.assert_allclose(reconstructed_R0, target_R0, rtol=1e-6)

    def test_with_real_data(self):
        from torchepid.data.loaders import load_contact_matrix, load_population

        C = load_contact_matrix("Italy", "all")
        Nk = load_population("Italy").to(torch.float64)
        beta = get_beta(R0=3.0, mu=0.1, Nk=Nk, C=C)
        assert beta > 0
        assert beta < 1  # should be reasonable


# ── stochastic_seirD_age_structure ───────────────────────────────────────────

class TestSEIRD:
    @pytest.fixture
    def params(self):
        nage = 4
        C = torch.eye(nage, dtype=torch.float64) * 5.0
        Nk = torch.tensor([25000.0, 30000.0, 25000.0, 20000.0], dtype=torch.float64)
        T = 50
        reductions = torch.ones(T, dtype=torch.float64)
        ifr = torch.tensor([0.001, 0.005, 0.01, 0.03], dtype=torch.float64)
        return dict(
            R0=2.5,
            eps=1.0 / 4.0,
            mu=1.0 / 2.5,
            C=C,
            Nk=Nk,
            I0_perc=0.001,
            T=T,
            reductions=reductions,
            ifr=ifr,
            Delta=14.0,
        )

    def test_returns_dict_of_tensors(self, params):
        torch.manual_seed(0)
        results = stochastic_seirD_age_structure(**params)
        expected_keys = {"S", "E", "I", "R", "D0", "D1", "D2"}
        assert set(results.keys()) == expected_keys
        for key in expected_keys:
            assert isinstance(results[key], torch.Tensor)
            assert results[key].shape == (params["T"], params["C"].shape[0])

    def test_non_negative(self, params):
        torch.manual_seed(1)
        results = stochastic_seirD_age_structure(**params)
        for key in ["S", "E", "I", "R", "D0", "D1", "D2"]:
            assert (results[key] >= -1e-6).all(), f"{key} has negative values"

    def test_initial_conditions(self, params):
        torch.manual_seed(2)
        results = stochastic_seirD_age_structure(**params)
        # D compartments start at 0
        for key in ["D0", "D1", "D2"]:
            np.testing.assert_allclose(results[key][0].numpy(), 0.0, atol=1e-10)


# ── EpiModel ─────────────────────────────────────────────────────────────────

class TestEpiModel:
    def test_sir_homogeneous(self):
        torch.manual_seed(42)
        model = EpiModel(compartments=["S", "I", "R"])
        model.add_transition("S", "I", rate=0.3, mediated_by="I")
        model.add_transition("I", "R", rate=0.1)
        results = model.run_simulations(N=10000, I0=50, T=100, Nsim=5)
        assert "S" in results
        assert "I" in results
        assert "R" in results
        assert results["S"].shape == (5, 100, 1)

    def test_seir_homogeneous(self):
        torch.manual_seed(42)
        model = EpiModel(compartments=["S", "E", "I", "R"])
        model.add_transition("S", "E", rate=0.04, mediated_by="I")
        model.add_transition("E", "I", rate=1.0 / 5)
        model.add_transition("I", "R", rate=1.0 / 7)
        results = model.run_simulations(N=100000, I0=20, T=180, Nsim=3)
        assert results["S"].shape == (3, 180, 1)
        assert results["R"].shape == (3, 180, 1)

    def test_conservation(self):
        torch.manual_seed(42)
        model = EpiModel(compartments=["S", "I", "R"])
        model.add_transition("S", "I", rate=0.3, mediated_by="I")
        model.add_transition("I", "R", rate=0.1)
        results = model.run_simulations(N=5000, I0=25, T=80, Nsim=3)
        total = results["S"] + results["I"] + results["R"]
        # sum over age groups (just 1 here)
        total_pop = total.sum(dim=-1)
        np.testing.assert_allclose(total_pop.numpy(), 5000.0, atol=1.0)

    def test_with_contact_matrix(self):
        torch.manual_seed(42)
        nage = 3
        C = torch.eye(nage, dtype=torch.float64) * 5.0
        Nk = torch.tensor([3000.0, 4000.0, 3000.0], dtype=torch.float64)
        model = EpiModel(compartments=["S", "I", "R"])
        model.add_transition("S", "I", rate=0.05, mediated_by="I")
        model.add_transition("I", "R", rate=0.1)
        results = model.run_simulations(
            N=10000, I0=30, T=60, Nsim=2, C=C, Nk=Nk
        )
        assert results["S"].shape == (2, 60, nage)
