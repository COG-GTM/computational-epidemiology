"""Network epidemic models operating on ``torch.sparse`` adjacency matrices."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch


def _set_seeds(
    n: int,
    p: float,
    n_sims: int = 1,
) -> torch.Tensor:
    """Randomly seed infected nodes.

    Parameters
    ----------
    n : int
        Number of nodes.
    p : float
        Probability each node starts infected.
    n_sims : int
        Number of parallel simulations.

    Returns
    -------
    torch.Tensor
        Integer tensor of shape ``(n_sims, n)`` with 1 = infected, 0 = susceptible.
    """
    return (torch.rand(n_sims, n) < p).long()


# ------------------------------------------------------------------ #
# SI model                                                           #
# ------------------------------------------------------------------ #


def SI_network(
    adj: torch.Tensor,
    beta: float,
    T_final: int,
    p: float,
    dt: float = 1.0,
    n_sims: int = 1,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """SI model on a sparse adjacency matrix.

    Infection propagation uses sparse matrix-vector multiplication:
    ``adj @ infected`` gives the number of infected neighbours per node.
    Stochastic infection draws use ``torch.distributions.Bernoulli``.

    Parameters
    ----------
    adj : torch.Tensor
        Sparse COO adjacency matrix of shape ``(N, N)``.
    beta : float
        Per-contact infection rate.
    T_final : int
        Final simulation time.
    p : float
        Fraction of initially infected nodes.
    dt : float
        Time-step size.
    n_sims : int
        Number of ensemble simulations (leading batch dimension).
    seed : int, optional
        Random seed.

    Returns
    -------
    status : torch.Tensor
        Final node states ``(n_sims, N)``.
    steps : torch.Tensor
        Time-step values.
    incidence : torch.Tensor
        New infections per step ``(n_sims, T)``.
    S : torch.Tensor
        Susceptible counts ``(n_sims, T+1)``.
    I : torch.Tensor
        Infected counts ``(n_sims, T+1)``.
    """
    if seed is not None:
        torch.manual_seed(seed)

    adj_f = adj.to(torch.float32)
    N = adj.shape[0]
    steps = torch.arange(0, T_final + dt, dt)
    T = len(steps)

    status = _set_seeds(N, p, n_sims)  # (n_sims, N)  0=S, 1=I

    S_list = [(status == 0).sum(dim=1)]
    I_list = [(status == 1).sum(dim=1)]
    inc_list: list[torch.Tensor] = []

    for _ in range(T):
        infected_f = status.float()  # (n_sims, N)
        # Number of infected neighbours per node: (n_sims, N)
        inf_neighbours = torch.mm(infected_f, adj_f.to_dense().t())

        # Probability of NOT getting infected by any infected neighbour
        # P(escape) = exp(-beta * dt) ^ (# infected neighbours)
        # P(infect) = 1 - P(escape)
        p_infect = 1.0 - torch.exp(-beta * dt * inf_neighbours)

        # Only susceptible nodes can be infected
        susceptible_mask = (status == 0)
        draws = torch.bernoulli(p_infect * susceptible_mask.float())
        new_infections = draws.long()

        inf_step = new_infections.sum(dim=1)
        inc_list.append(inf_step)

        # Update status
        status = status | new_infections  # 0|1 = 1

        S_list.append((status == 0).sum(dim=1))
        I_list.append((status == 1).sum(dim=1))

    incidence = torch.stack(inc_list, dim=1)  # (n_sims, T)
    S = torch.stack(S_list, dim=1)  # (n_sims, T+1)
    I = torch.stack(I_list, dim=1)

    if n_sims == 1:
        return status.squeeze(0), steps, incidence.squeeze(0), S.squeeze(0), I.squeeze(0)
    return status, steps, incidence, S, I


# ------------------------------------------------------------------ #
# SIS model                                                          #
# ------------------------------------------------------------------ #


def SIS_network(
    adj: torch.Tensor,
    beta: float,
    mu: float,
    T_final: int,
    p: float,
    dt: float = 1.0,
    n_sims: int = 1,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """SIS model on a sparse adjacency matrix.

    Parameters
    ----------
    adj : torch.Tensor
        Sparse COO adjacency matrix ``(N, N)``.
    beta : float
        Per-contact infection rate.
    mu : float
        Recovery rate.
    T_final : int
        Final simulation time.
    p : float
        Fraction of initially infected.
    dt : float
        Time-step size.
    n_sims : int
        Number of ensemble simulations.
    seed : int, optional
        Random seed.

    Returns
    -------
    status, steps, incidence, S, I
        Same semantics as :func:`SI_network`.
    """
    if seed is not None:
        torch.manual_seed(seed)

    adj_f = adj.to(torch.float32)
    N = adj.shape[0]
    steps = torch.arange(0, T_final + dt, dt)
    T = len(steps)

    status = _set_seeds(N, p, n_sims)  # 0=S, 1=I

    S_list = [(status == 0).sum(dim=1)]
    I_list = [(status == 1).sum(dim=1)]
    inc_list: list[torch.Tensor] = []

    adj_dense = adj_f.to_dense()

    for _ in range(T):
        infected_f = status.float()
        inf_neighbours = torch.mm(infected_f, adj_dense.t())

        # Infection
        p_infect = 1.0 - torch.exp(-beta * dt * inf_neighbours)
        susceptible_mask = (status == 0).float()
        new_infections = torch.bernoulli(p_infect * susceptible_mask).long()

        # Recovery
        p_recover = mu * dt
        infected_mask = (status == 1).float()
        recoveries = torch.bernoulli(
            torch.full_like(infected_mask, p_recover) * infected_mask
        ).long()

        inf_step = new_infections.sum(dim=1)
        inc_list.append(inf_step)

        # Update: infections first, then recoveries (a node infected this
        # step cannot recover in the same step)
        status = status | new_infections
        status = status * (1 - recoveries)  # recovered → 0

        S_list.append((status == 0).sum(dim=1))
        I_list.append(status.sum(dim=1))

    incidence = torch.stack(inc_list, dim=1)
    S = torch.stack(S_list, dim=1)
    I = torch.stack(I_list, dim=1)

    if n_sims == 1:
        return status.squeeze(0), steps, incidence.squeeze(0), S.squeeze(0), I.squeeze(0)
    return status, steps, incidence, S, I


# ------------------------------------------------------------------ #
# SIS with vaccination                                               #
# ------------------------------------------------------------------ #


def SIS_network_vax(
    adj: torch.Tensor,
    beta: float,
    mu: float,
    T_final: int,
    p: float,
    p_vax: float = 0.0,
    vax_strategy: Optional[Callable[..., torch.Tensor]] = None,
    dt: float = 1.0,
    n_sims: int = 1,
    seed: Optional[int] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """SIS model with pluggable vaccination strategy.

    Node states: 0 = susceptible, 1 = infected, 2 = vaccinated.

    Parameters
    ----------
    adj : torch.Tensor
        Sparse adjacency matrix ``(N, N)``.
    beta, mu, T_final, p, dt, n_sims, seed
        Same as :func:`SIS_network`.
    p_vax : float
        Fraction of nodes to vaccinate at ``t = 0``.
    vax_strategy : callable, optional
        ``f(status, p_vax, adj) -> status``.  If ``None``, no vaccination
        is applied.

    Returns
    -------
    status, steps, incidence, S, I, V
    """
    if seed is not None:
        torch.manual_seed(seed)

    adj_f = adj.to(torch.float32)
    N = adj.shape[0]
    steps = torch.arange(0, T_final + dt, dt)
    T = len(steps)

    status = _set_seeds(N, p, n_sims)  # 0=S, 1=I

    # Apply vaccination strategy
    if vax_strategy is not None and p_vax > 0:
        status = vax_strategy(status, p_vax, adj)

    S_list = [(status == 0).sum(dim=1)]
    I_list = [(status == 1).sum(dim=1)]
    V_list = [(status == 2).sum(dim=1)]
    inc_list: list[torch.Tensor] = []

    adj_dense = adj_f.to_dense()

    for _ in range(T):
        infected_f = (status == 1).float()
        inf_neighbours = torch.mm(infected_f, adj_dense.t())

        # Infection (only susceptible nodes, status == 0)
        p_infect = 1.0 - torch.exp(-beta * dt * inf_neighbours)
        susceptible_mask = (status == 0).float()
        new_infections = torch.bernoulli(p_infect * susceptible_mask).long()

        # Recovery
        p_recover = mu * dt
        infected_mask = (status == 1).float()
        recoveries = torch.bernoulli(
            torch.full_like(infected_mask, p_recover) * infected_mask
        ).long()

        inf_step = new_infections.sum(dim=1)
        inc_list.append(inf_step)

        # Update: new infections → 1, recoveries → 0
        # Vaccinated nodes (2) are never touched here because susceptible_mask
        # excludes them.
        status = torch.where(new_infections == 1, torch.ones_like(status), status)
        status = torch.where(
            (recoveries == 1) & (status == 1), torch.zeros_like(status), status
        )

        S_list.append((status == 0).sum(dim=1))
        I_list.append((status == 1).sum(dim=1))
        V_list.append((status == 2).sum(dim=1))

    incidence = torch.stack(inc_list, dim=1)
    S = torch.stack(S_list, dim=1)
    I = torch.stack(I_list, dim=1)
    V = torch.stack(V_list, dim=1)

    if n_sims == 1:
        return (
            status.squeeze(0),
            steps,
            incidence.squeeze(0),
            S.squeeze(0),
            I.squeeze(0),
            V.squeeze(0),
        )
    return status, steps, incidence, S, I, V


# ------------------------------------------------------------------ #
# Epidemic threshold                                                 #
# ------------------------------------------------------------------ #


def compute_threshold(adj: torch.Tensor) -> float:
    """Compute the epidemic threshold ``<k> / <k^2>`` from a sparse adjacency.

    Parameters
    ----------
    adj : torch.Tensor
        Sparse adjacency matrix.

    Returns
    -------
    float
        Epidemic threshold value.
    """
    degrees = torch.sparse.sum(adj, dim=1).to_dense()
    k_mean = degrees.mean()
    k2_mean = (degrees ** 2).mean()
    if k2_mean == 0:
        return float("inf")
    return (k_mean / k2_mean).item()
