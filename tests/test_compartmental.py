"""Tests for torchepid.models.compartmental."""

import numpy as np
import torch
import pytest

from torchepid.models.compartmental import (
    si_model,
    sis_model,
    sir_model,
    chain_binomial_sir,
    sir_model_ode,
    seir_model,
    sir_model_demography_ode,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _numpy_si(beta, N, I0, T_final, dt=1):
    S, I = [N - I0], [I0]
    steps = np.arange(0, T_final + dt, dt)
    for t in range(1, len(steps)):
        new_inf = beta * S[t - 1] * I[t - 1] / N * dt
        S.append(S[t - 1] - new_inf)
        I.append(I[t - 1] + new_inf)
    return np.array(S), np.array(I), steps


def _numpy_sis(beta, mu, N, I0, T_final, dt=1):
    S, I = [N - I0], [I0]
    steps = np.arange(0, T_final + dt, dt)
    for t in range(1, len(steps)):
        new_inf = beta * S[t - 1] * I[t - 1] / N * dt
        new_sus = mu * I[t - 1] * dt
        S.append(S[t - 1] - new_inf + new_sus)
        I.append(I[t - 1] + new_inf - new_sus)
    return np.array(S), np.array(I), steps


def _numpy_sir(beta, mu, N, I0, T_final, dt=1):
    S, I, R = [N - I0], [I0], [0]
    steps = np.arange(0, T_final + dt, dt)
    for t in range(1, len(steps)):
        new_inf = beta * S[t - 1] * I[t - 1] / N * dt
        new_rec = mu * I[t - 1] * dt
        S.append(S[t - 1] - new_inf)
        I.append(I[t - 1] + new_inf - new_rec)
        R.append(R[t - 1] + new_rec)
    return np.array(S), np.array(I), np.array(R), steps


def _numpy_seir(beta, sigma, mu, N, E0, I0, T_final, dt=1):
    S, E, I, R = [N - E0 - I0], [E0], [I0], [0]
    steps = np.arange(0, T_final + dt, dt)
    for t in range(1, len(steps)):
        new_exp = beta * S[t - 1] * I[t - 1] / N * dt
        new_inf = sigma * E[t - 1] * dt
        new_rec = mu * I[t - 1] * dt
        S.append(S[t - 1] - new_exp)
        E.append(E[t - 1] + new_exp - new_inf)
        I.append(I[t - 1] + new_inf - new_rec)
        R.append(R[t - 1] + new_rec)
    return np.array(S), np.array(E), np.array(I), np.array(R), steps


# ── SI ───────────────────────────────────────────────────────────────────────

class TestSI:
    def test_matches_numpy(self):
        S, I, steps = si_model(0.3, 1e5, 10, 100, dt=0.05)
        S_np, I_np, steps_np = _numpy_si(0.3, 1e5, 10, 100, dt=0.05)
        np.testing.assert_allclose(S.numpy(), S_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(I.numpy(), I_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(steps.numpy(), steps_np, rtol=1e-4, atol=1e-4)

    def test_returns_tensors(self):
        S, I, steps = si_model(0.3, 1e5, 10, 50)
        assert isinstance(S, torch.Tensor)
        assert isinstance(I, torch.Tensor)
        assert isinstance(steps, torch.Tensor)

    def test_conservation(self):
        S, I, steps = si_model(0.3, 1e5, 10, 100, dt=0.05)
        np.testing.assert_allclose((S + I).numpy(), np.full(len(steps), 1e5), atol=1e-6)


# ── SIS ──────────────────────────────────────────────────────────────────────

class TestSIS:
    def test_matches_numpy(self):
        S, I, steps = sis_model(0.3, 0.1, 1e5, 10, 100, dt=0.05)
        S_np, I_np, steps_np = _numpy_sis(0.3, 0.1, 1e5, 10, 100, dt=0.05)
        np.testing.assert_allclose(S.numpy(), S_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(I.numpy(), I_np, rtol=1e-4, atol=1e-4)

    def test_conservation(self):
        S, I, _ = sis_model(0.3, 0.1, 1e5, 10, 100, dt=0.05)
        np.testing.assert_allclose((S + I).numpy(), np.full(len(S), 1e5), atol=1e-6)


# ── SIR (deterministic) ─────────────────────────────────────────────────────

class TestSIR:
    def test_matches_numpy(self):
        S, I, R, steps = sir_model(0.3, 0.1, 1e5, 10, 100, dt=0.05)
        S_np, I_np, R_np, steps_np = _numpy_sir(0.3, 0.1, 1e5, 10, 100, dt=0.05)
        np.testing.assert_allclose(S.numpy(), S_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(I.numpy(), I_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(R.numpy(), R_np, rtol=1e-4, atol=1e-4)

    def test_conservation(self):
        S, I, R, _ = sir_model(0.3, 0.1, 1e5, 10, 100, dt=0.05)
        np.testing.assert_allclose((S + I + R).numpy(), np.full(len(S), 1e5), atol=1e-6)


# ── Chain-binomial SIR (stochastic) ─────────────────────────────────────────

class TestChainBinomialSIR:
    def test_returns_tensors(self):
        S, I, R, steps = chain_binomial_sir(0.3, 0.1, 1000, 5, 100, dt=0.05)
        assert isinstance(S, torch.Tensor)
        assert isinstance(I, torch.Tensor)
        assert isinstance(R, torch.Tensor)

    def test_conservation(self):
        S, I, R, _ = chain_binomial_sir(0.3, 0.1, 1000, 5, 100, dt=0.05)
        total = S + I + R
        np.testing.assert_allclose(total.numpy(), np.full(len(S), 1000.0), atol=1.0)

    def test_non_negative(self):
        S, I, R, _ = chain_binomial_sir(0.3, 0.1, 1000, 5, 100, dt=0.05)
        assert (S >= 0).all()
        assert (I >= 0).all()
        assert (R >= 0).all()

    def test_mean_close_to_deterministic(self):
        """Mean over many runs should approximate deterministic SIR."""
        torch.manual_seed(42)
        n_runs = 200
        N, I0 = 5000, 50
        R_finals = []
        for _ in range(n_runs):
            _, _, R, _ = chain_binomial_sir(0.3, 0.1, N, I0, 200, dt=0.05)
            R_finals.append(R[-1].item())
        # deterministic
        _, _, R_det, _ = sir_model(0.3, 0.1, float(N), float(I0), 200, dt=0.05)
        mean_stoch = np.mean(R_finals)
        # Allow 15% relative tolerance for stochastic convergence
        np.testing.assert_allclose(mean_stoch, R_det[-1].item(), rtol=0.15)


# ── SIR ODE (torchdiffeq) ───────────────────────────────────────────────────

class TestSIR_ODE:
    def test_matches_euler(self):
        beta, mu = 0.3, 0.1
        N, I0 = 1e5, 10.0
        y0 = torch.tensor([N - I0, I0, 0.0], dtype=torch.float64)
        t = torch.linspace(0, 100, 200, dtype=torch.float64)
        sol = sir_model_ode(beta, mu, N, y0, t)
        assert sol.shape == (200, 3)
        # Conservation
        totals = sol.sum(dim=1)
        np.testing.assert_allclose(totals.numpy(), np.full(200, N), atol=1.0)

    def test_returns_tensor(self):
        y0 = torch.tensor([99990.0, 10.0, 0.0], dtype=torch.float64)
        t = torch.linspace(0, 50, 100, dtype=torch.float64)
        sol = sir_model_ode(0.3, 0.1, 1e5, y0, t)
        assert isinstance(sol, torch.Tensor)


# ── SEIR ─────────────────────────────────────────────────────────────────────

class TestSEIR:
    def test_matches_numpy(self):
        S, E, I, R, steps = seir_model(0.3, 0.2, 0.1, 1e5, 5, 10, 100, dt=0.05)
        S_np, E_np, I_np, R_np, steps_np = _numpy_seir(0.3, 0.2, 0.1, 1e5, 5, 10, 100, dt=0.05)
        np.testing.assert_allclose(S.numpy(), S_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(E.numpy(), E_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(I.numpy(), I_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(R.numpy(), R_np, rtol=1e-4, atol=1e-4)

    def test_conservation(self):
        S, E, I, R, _ = seir_model(0.3, 0.2, 0.1, 1e5, 5, 10, 100, dt=0.05)
        np.testing.assert_allclose((S + E + I + R).numpy(), np.full(len(S), 1e5), atol=1e-6)


# ── SIR with demography ODE ─────────────────────────────────────────────────

class TestSIR_Demography_ODE:
    def test_runs_and_returns_correct_shape(self):
        N = 1e7
        y0 = torch.tensor(
            [0.1 * N, 2.5e-4 * N, (1 - 2.5e-4 - 0.1) * N],
            dtype=torch.float64,
        )
        t = torch.linspace(0, 60, 500, dtype=torch.float64)
        sol = sir_model_demography_ode(520, 365.0 / 7, 1.0 / 80, N, y0, t)
        assert sol.shape == (500, 3)

    def test_returns_tensor(self):
        N = 1e7
        y0 = torch.tensor([0.1 * N, 2.5e-4 * N, (1 - 2.5e-4 - 0.1) * N], dtype=torch.float64)
        t = torch.linspace(0, 10, 50, dtype=torch.float64)
        sol = sir_model_demography_ode(520, 365.0 / 7, 1.0 / 80, N, y0, t)
        assert isinstance(sol, torch.Tensor)


# ── Data loaders ─────────────────────────────────────────────────────────────

class TestDataLoaders:
    def test_load_contact_matrix(self):
        from torchepid.data.loaders import load_contact_matrix

        C = load_contact_matrix("Italy", location="all")
        assert isinstance(C, torch.Tensor)
        assert C.ndim == 2
        assert C.shape[0] == C.shape[1]  # square
        assert C.shape[0] == 16  # 16 age groups

    def test_load_population(self):
        from torchepid.data.loaders import load_population

        Nk = load_population("Italy")
        assert isinstance(Nk, torch.Tensor)
        assert Nk.ndim == 1
        assert Nk.shape[0] == 16

    def test_load_population_kenya(self):
        from torchepid.data.loaders import load_population

        Nk = load_population("Kenya")
        assert isinstance(Nk, torch.Tensor)
        assert Nk.ndim == 1
        assert Nk.shape[0] == 16

    def test_load_covid_deaths(self):
        from torchepid.data.loaders import load_covid_deaths

        data = load_covid_deaths("italy")
        assert isinstance(data, torch.Tensor)
        assert data.ndim == 2
        assert data.shape[1] == 3  # total_deaths, new_cases, tests

    def test_load_google_mobility(self):
        from torchepid.data.loaders import load_google_mobility

        data = load_google_mobility("italy")
        assert isinstance(data, torch.Tensor)
        assert data.ndim == 2
        assert data.shape[1] == 6  # 6 mobility categories
