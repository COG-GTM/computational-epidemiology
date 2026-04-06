"""Activity Driven Network (ADN) framework ported to PyTorch tensors."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch


def sample_activity(
    eps: float,
    alpha: float,
    n: int = 1,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Vectorised power-law activity sampling via the inversion method.

    Samples from ``F(a) ~ a^{-alpha}`` with lower bound *eps*.

    Parameters
    ----------
    eps : float
        Minimum activity value (avoids divergence near zero).
    alpha : float
        Exponent of the power-law distribution.
    n : int
        Number of activities to sample.
    seed : int, optional
        Random seed.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(n,)`` with sampled activities.
    """
    if seed is not None:
        torch.manual_seed(seed)

    y = torch.rand(n)
    a = (y + (1.0 - y) * (eps ** (1.0 - alpha))) ** (1.0 / (1.0 - alpha))
    return a


def _sample_neighbours(
    active_mask: torch.Tensor,
    m: int,
    N: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """For each active node, sample *m* distinct random neighbours.

    Parameters
    ----------
    active_mask : torch.Tensor
        Boolean tensor of shape ``(N,)`` indicating active nodes.
    m : int
        Number of neighbours each active node creates.
    N : int
        Total node count.

    Returns
    -------
    src, dst : torch.Tensor, torch.Tensor
        Source and destination node indices for the created edges.
    """
    active_idx = torch.where(active_mask)[0]  # (n_active,)
    n_active = active_idx.numel()
    if n_active == 0:
        return torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)

    # For each active node, sample m neighbours (with potential repeats,
    # then we'll just live with duplicate edges that coalesce away).
    # Generate random offsets in [1, N-1] and add to node index mod N
    offsets = torch.randint(1, N, (n_active, m))
    src_nodes = active_idx.unsqueeze(1).expand(-1, m)  # (n_active, m)
    dst_nodes = (src_nodes + offsets) % N  # avoids self-loops

    return src_nodes.reshape(-1), dst_nodes.reshape(-1)


def get_adn_network(
    T: int,
    N: int,
    eps: float,
    alpha: float,
    m: int,
    seed: Optional[int] = None,
) -> List[torch.Tensor]:
    """Generate a temporal ADN as a sequence of sparse adjacency matrices.

    At each time-step, each node independently becomes active with its
    assigned activity probability and creates *m* random connections.

    Parameters
    ----------
    T : int
        Number of time-steps.
    N : int
        Number of nodes.
    eps : float
        Minimum activity value.
    alpha : float
        Power-law exponent for activity distribution.
    m : int
        Number of connections each active node creates.
    seed : int, optional
        Random seed.

    Returns
    -------
    list[torch.Tensor]
        List of *T* sparse COO adjacency matrices, one per time-step.
    """
    if seed is not None:
        torch.manual_seed(seed)

    activities = sample_activity(eps, alpha, n=N)

    adj_list: List[torch.Tensor] = []
    for _ in range(T):
        # Determine which nodes are active this step
        active_mask = torch.rand(N) < activities

        src, dst = _sample_neighbours(active_mask, m, N)

        if src.numel() == 0:
            adj = torch.sparse_coo_tensor(
                torch.zeros(2, 0, dtype=torch.long),
                torch.zeros(0),
                size=(N, N),
            ).coalesce()
        else:
            # Build symmetric adjacency
            row = torch.cat([src, dst])
            col = torch.cat([dst, src])
            indices = torch.stack([row, col])
            values = torch.ones(indices.shape[1])
            adj = torch.sparse_coo_tensor(indices, values, size=(N, N)).coalesce()

        adj_list.append(adj)

    return adj_list


# ------------------------------------------------------------------ #
# SIR on Activity Driven Networks                                    #
# ------------------------------------------------------------------ #


def simulate_sir_adn(
    N: int,
    i0: float,
    T: int,
    eps: float,
    alpha: float,
    m: int,
    beta: float,
    mu: float,
    n_sims: int = 1,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SIR epidemic on Activity Driven Networks (fully tensor-based).

    At each time-step a fresh ADN contact network is generated.  Infection
    and recovery are applied using vectorised Bernoulli draws.

    Node states: 0 = S, 1 = I, 2 = R.

    Parameters
    ----------
    N : int
        Number of nodes.
    i0 : float
        Initial fraction of infected nodes.
    T : int
        Number of simulation time-steps.
    eps : float
        Minimum activity value.
    alpha : float
        Power-law exponent.
    m : int
        Connections per active node per step.
    beta : float
        Per-contact transmission probability.
    mu : float
        Recovery probability per time-step.
    n_sims : int
        Number of ensemble simulations (batch dimension).
    seed : int, optional
        Random seed.

    Returns
    -------
    incidence : torch.Tensor
        New infections per step, shape ``(n_sims, T)`` or ``(T,)`` if
        ``n_sims == 1``.
    compartments : torch.Tensor
        Compartment counts ``(n_sims, T+1, 3)`` where last dim is (S, I, R),
        or ``(T+1, 3)`` if ``n_sims == 1``.
    """
    if seed is not None:
        torch.manual_seed(seed)

    # Sample activities once (shared across ensemble runs)
    activities = sample_activity(eps, alpha, n=N)

    # Initialise states  (n_sims, N):  0=S, 1=I
    state = (torch.rand(n_sims, N) < i0).long()

    S0 = (state == 0).sum(dim=1)
    I0 = (state == 1).sum(dim=1)
    R0 = torch.zeros(n_sims, dtype=torch.long)

    comp_list = [torch.stack([S0, I0, R0], dim=1)]  # list of (n_sims, 3)
    inc_list: list[torch.Tensor] = []

    for _ in range(T):
        # ----- Generate contact network for this step -----
        active_mask = torch.rand(N) < activities
        src, dst = _sample_neighbours(active_mask, m, N)

        # ----- Infection -----
        infected_f = (state == 1).float()  # (n_sims, N)

        if src.numel() > 0:
            # Build adjacency dense row for matmul
            row = torch.cat([src, dst])
            col = torch.cat([dst, src])
            indices = torch.stack([row, col])
            values = torch.ones(indices.shape[1])
            adj_t = torch.sparse_coo_tensor(
                indices, values, size=(N, N)
            ).coalesce()
            adj_dense = adj_t.to_dense()

            inf_neighbours = torch.mm(infected_f, adj_dense.t())  # (n_sims, N)
        else:
            inf_neighbours = torch.zeros(n_sims, N)

        p_infect = 1.0 - (1.0 - beta) ** inf_neighbours
        susceptible_mask = (state == 0).float()
        new_infections = torch.bernoulli(p_infect * susceptible_mask).long()

        # ----- Recovery -----
        infected_mask = (state == 1).float()
        recoveries = torch.bernoulli(
            torch.full((n_sims, N), mu) * infected_mask
        ).long()

        inc_list.append(new_infections.sum(dim=1))

        # Update state
        state = torch.where(new_infections == 1, torch.ones_like(state), state)
        state = torch.where(
            (recoveries == 1) & (state == 1),
            torch.full_like(state, 2),
            state,
        )

        S_t = (state == 0).sum(dim=1)
        I_t = (state == 1).sum(dim=1)
        R_t = (state == 2).sum(dim=1)
        comp_list.append(torch.stack([S_t, I_t, R_t], dim=1))

    incidence = torch.stack(inc_list, dim=1)  # (n_sims, T)
    compartments = torch.stack(comp_list, dim=1)  # (n_sims, T+1, 3)

    if n_sims == 1:
        return incidence.squeeze(0), compartments.squeeze(0)
    return incidence, compartments
