"""Compartmental epidemic models implemented with PyTorch tensors.

Ported from:
- notebooks/compartmental_models/compartmental_models_1_solution.ipynb
- notebooks/compartmental_models/compartmental_models_2_solution.ipynb
"""

from typing import Tuple

import torch
from torch import Tensor
import torchdiffeq


# ---------------------------------------------------------------------------
# SI model (Euler)
# ---------------------------------------------------------------------------

def si_model(
    beta: float,
    N: float,
    I0: float,
    T_final: float,
    dt: float = 1.0,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Simulate the SI model using discrete Euler steps.

    Parameters
    ----------
    beta : float
        Infection rate.
    N : float
        Total population size.
    I0 : float
        Initial number of infected individuals.
    T_final : float
        Final simulation time.
    dt : float, optional
        Time step size (default 1).

    Returns
    -------
    S : Tensor
        Susceptible counts over time.
    I : Tensor
        Infected counts over time.
    steps : Tensor
        Time points.
    """
    steps = torch.arange(0, T_final + dt, dt, dtype=torch.float64)
    n_steps = steps.shape[0]
    S = torch.zeros(n_steps, dtype=torch.float64)
    I = torch.zeros(n_steps, dtype=torch.float64)
    S[0] = N - I0
    I[0] = I0

    for t in range(1, n_steps):
        new_inf = beta * S[t - 1] * I[t - 1] / N * dt
        S[t] = S[t - 1] - new_inf
        I[t] = I[t - 1] + new_inf

    return S, I, steps


# ---------------------------------------------------------------------------
# SIS model (Euler)
# ---------------------------------------------------------------------------

def sis_model(
    beta: float,
    mu: float,
    N: float,
    I0: float,
    T_final: float,
    dt: float = 1.0,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Simulate the SIS model using discrete Euler steps.

    Parameters
    ----------
    beta : float
        Infection rate.
    mu : float
        Recovery rate.
    N : float
        Total population size.
    I0 : float
        Initial number of infected individuals.
    T_final : float
        Final simulation time.
    dt : float, optional
        Time step size (default 1).

    Returns
    -------
    S : Tensor
        Susceptible counts over time.
    I : Tensor
        Infected counts over time.
    steps : Tensor
        Time points.
    """
    steps = torch.arange(0, T_final + dt, dt, dtype=torch.float64)
    n_steps = steps.shape[0]
    S = torch.zeros(n_steps, dtype=torch.float64)
    I = torch.zeros(n_steps, dtype=torch.float64)
    S[0] = N - I0
    I[0] = I0

    for t in range(1, n_steps):
        new_inf = beta * S[t - 1] * I[t - 1] / N * dt
        new_sus = mu * I[t - 1] * dt
        S[t] = S[t - 1] - new_inf + new_sus
        I[t] = I[t - 1] + new_inf - new_sus

    return S, I, steps


# ---------------------------------------------------------------------------
# SIR model (Euler)
# ---------------------------------------------------------------------------

def sir_model(
    beta: float,
    mu: float,
    N: float,
    I0: float,
    T_final: float,
    dt: float = 1.0,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Simulate the deterministic SIR model using discrete Euler steps.

    Parameters
    ----------
    beta : float
        Infection rate.
    mu : float
        Recovery rate.
    N : float
        Total population size.
    I0 : float
        Initial number of infected individuals.
    T_final : float
        Final simulation time.
    dt : float, optional
        Time step size (default 1).

    Returns
    -------
    S : Tensor
        Susceptible counts over time.
    I : Tensor
        Infected counts over time.
    R : Tensor
        Recovered counts over time.
    steps : Tensor
        Time points.
    """
    steps = torch.arange(0, T_final + dt, dt, dtype=torch.float64)
    n_steps = steps.shape[0]
    S = torch.zeros(n_steps, dtype=torch.float64)
    I = torch.zeros(n_steps, dtype=torch.float64)
    R = torch.zeros(n_steps, dtype=torch.float64)
    S[0] = N - I0
    I[0] = I0
    R[0] = 0.0

    for t in range(1, n_steps):
        new_inf = beta * S[t - 1] * I[t - 1] / N * dt
        new_rec = mu * I[t - 1] * dt
        S[t] = S[t - 1] - new_inf
        I[t] = I[t - 1] + new_inf - new_rec
        R[t] = R[t - 1] + new_rec

    return S, I, R, steps


# ---------------------------------------------------------------------------
# Stochastic SIR (chain-binomial)
# ---------------------------------------------------------------------------

def chain_binomial_sir(
    beta: float,
    mu: float,
    N: int,
    I0: int,
    T_final: float,
    dt: float = 1.0,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Simulate the stochastic SIR model using chain-binomial draws.

    Uses ``torch.distributions.Binomial`` instead of ``np.random.binomial``.

    Parameters
    ----------
    beta : float
        Infection rate.
    mu : float
        Recovery rate.
    N : int
        Total population size.
    I0 : int
        Initial number of infected individuals.
    T_final : float
        Final simulation time.
    dt : float, optional
        Time step size (default 1).

    Returns
    -------
    S : Tensor
        Susceptible counts over time.
    I : Tensor
        Infected counts over time.
    R : Tensor
        Recovered counts over time.
    steps : Tensor
        Time points.
    """
    steps = torch.arange(0, T_final + dt, dt, dtype=torch.float64)
    n_steps = steps.shape[0]
    S = torch.zeros(n_steps, dtype=torch.float64)
    I = torch.zeros(n_steps, dtype=torch.float64)
    R = torch.zeros(n_steps, dtype=torch.float64)
    S[0] = float(N - I0)
    I[0] = float(I0)
    R[0] = 0.0

    for t in range(1, n_steps):
        s_val = S[t - 1]
        i_val = I[t - 1]

        p_inf = (beta * i_val / N * dt).clamp(0.0, 1.0)
        p_rec = torch.tensor(mu * dt, dtype=torch.float64).clamp(0.0, 1.0)

        new_inf = torch.distributions.Binomial(
            total_count=s_val, probs=p_inf
        ).sample()
        new_rec = torch.distributions.Binomial(
            total_count=i_val, probs=p_rec
        ).sample()

        S[t] = s_val - new_inf
        I[t] = i_val + new_inf - new_rec
        R[t] = R[t - 1] + new_rec

    return S, I, R, steps


# ---------------------------------------------------------------------------
# ODE-based SIR  (torchdiffeq)
# ---------------------------------------------------------------------------

class _SIR_ODE(torch.nn.Module):
    """Right-hand side of the SIR ODE system for ``torchdiffeq``."""

    def __init__(self, beta: float, mu: float, N: float) -> None:
        super().__init__()
        self.beta = beta
        self.mu = mu
        self.N = N

    def forward(self, t: Tensor, y: Tensor) -> Tensor:  # noqa: ARG002  (t unused)
        S, I, _R = y[0], y[1], y[2]
        dSdt = -self.beta * I * S / self.N
        dIdt = self.beta * I * S / self.N - self.mu * I
        dRdt = self.mu * I
        return torch.stack([dSdt, dIdt, dRdt])


def sir_model_ode(
    beta: float,
    mu: float,
    N: float,
    y0: Tensor,
    t: Tensor,
) -> Tensor:
    """Solve the SIR ODE system using ``torchdiffeq.odeint``.

    Parameters
    ----------
    beta : float
        Infection rate.
    mu : float
        Recovery rate.
    N : float
        Total population size.
    y0 : Tensor
        Initial state ``[S0, I0, R0]`` (shape ``(3,)``).
    t : Tensor
        Time points at which to evaluate the solution.

    Returns
    -------
    sol : Tensor
        Solution array of shape ``(len(t), 3)`` with columns ``[S, I, R]``.
    """
    y0 = y0.to(torch.float64)
    t = t.to(torch.float64)
    func = _SIR_ODE(beta, mu, N)
    sol = torchdiffeq.odeint(func, y0, t)
    return sol


# ---------------------------------------------------------------------------
# SEIR model (Euler)
# ---------------------------------------------------------------------------

def seir_model(
    beta: float,
    sigma: float,
    mu: float,
    N: float,
    E0: float,
    I0: float,
    T_final: float,
    dt: float = 1.0,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Simulate the SEIR model using discrete Euler steps.

    Parameters
    ----------
    beta : float
        Infection rate.
    sigma : float
        Rate at which exposed become infectious (1 / incubation period).
    mu : float
        Recovery rate.
    N : float
        Total population size.
    E0 : float
        Initial number of exposed individuals.
    I0 : float
        Initial number of infected individuals.
    T_final : float
        Final simulation time.
    dt : float, optional
        Time step size (default 1).

    Returns
    -------
    S : Tensor
    E : Tensor
    I : Tensor
    R : Tensor
    steps : Tensor
    """
    steps = torch.arange(0, T_final + dt, dt, dtype=torch.float64)
    n_steps = steps.shape[0]
    S = torch.zeros(n_steps, dtype=torch.float64)
    E = torch.zeros(n_steps, dtype=torch.float64)
    I = torch.zeros(n_steps, dtype=torch.float64)
    R = torch.zeros(n_steps, dtype=torch.float64)
    S[0] = N - E0 - I0
    E[0] = E0
    I[0] = I0
    R[0] = 0.0

    for t in range(1, n_steps):
        new_exposed = beta * S[t - 1] * I[t - 1] / N * dt
        new_infectious = sigma * E[t - 1] * dt
        new_recovered = mu * I[t - 1] * dt
        S[t] = S[t - 1] - new_exposed
        E[t] = E[t - 1] + new_exposed - new_infectious
        I[t] = I[t - 1] + new_infectious - new_recovered
        R[t] = R[t - 1] + new_recovered

    return S, E, I, R, steps


# ---------------------------------------------------------------------------
# SIR with demography ODE (torchdiffeq)
# ---------------------------------------------------------------------------

class _SIR_Demography_ODE(torch.nn.Module):
    """Right-hand side of the SIR model with demography."""

    def __init__(self, beta: float, mu: float, gamma: float, N: float) -> None:
        super().__init__()
        self.beta = beta
        self.mu = mu
        self.gamma = gamma
        self.N = N

    def forward(self, t: Tensor, y: Tensor) -> Tensor:  # noqa: ARG002
        S, I, _R = y[0], y[1], y[2]
        dSdt = self.gamma * self.N - self.beta * I * S / self.N - self.gamma * S
        dIdt = self.beta * I * S / self.N - self.mu * I - self.gamma * I
        dRdt = self.mu * I - self.gamma * _R
        return torch.stack([dSdt, dIdt, dRdt])


def sir_model_demography_ode(
    beta: float,
    mu: float,
    gamma: float,
    N: float,
    y0: Tensor,
    t: Tensor,
) -> Tensor:
    """Solve the SIR-with-demography ODE using ``torchdiffeq.odeint``.

    Parameters
    ----------
    beta : float
        Infection rate.
    mu : float
        Recovery rate.
    gamma : float
        Birth/death rate.
    N : float
        Total population size.
    y0 : Tensor
        Initial state ``[S0, I0, R0]`` (shape ``(3,)``).
    t : Tensor
        Time points at which to evaluate the solution.

    Returns
    -------
    sol : Tensor
        Solution array of shape ``(len(t), 3)`` with columns ``[S, I, R]``.
    """
    y0 = y0.to(torch.float64)
    t = t.to(torch.float64)
    func = _SIR_Demography_ODE(beta, mu, gamma, N)
    sol = torchdiffeq.odeint(func, y0, t)
    return sol
