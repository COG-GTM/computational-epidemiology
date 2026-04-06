"""Vaccination / immunization strategies operating on sparse adjacency tensors."""

from __future__ import annotations

import torch


def random_vaccination(
    status: torch.Tensor,
    p: float,
    adj: torch.Tensor,
) -> torch.Tensor:
    """Random immunization strategy.

    Randomly selects a fraction *p* of nodes and sets their status to 2
    (vaccinated).

    Parameters
    ----------
    status : torch.Tensor
        Node states of shape ``(n_sims, N)`` or ``(N,)``.
    p : float
        Fraction of nodes to vaccinate.
    adj : torch.Tensor
        Sparse adjacency matrix (unused but accepted for API consistency).

    Returns
    -------
    torch.Tensor
        Updated status tensor.
    """
    squeeze = False
    if status.dim() == 1:
        status = status.unsqueeze(0)
        squeeze = True

    n_sims, N = status.shape
    n_vax = int(p * N)
    if n_vax == 0:
        return status.squeeze(0) if squeeze else status

    for s in range(n_sims):
        idx = torch.randperm(N)[:n_vax]
        status[s, idx] = 2

    return status.squeeze(0) if squeeze else status


def targeted_vaccination(
    status: torch.Tensor,
    p: float,
    adj: torch.Tensor,
) -> torch.Tensor:
    """Degree-based targeted immunization.

    Vaccinates the top *p* fraction of nodes sorted by degree (highest
    degree first).

    Parameters
    ----------
    status : torch.Tensor
        Node states ``(n_sims, N)`` or ``(N,)``.
    p : float
        Fraction of nodes to vaccinate.
    adj : torch.Tensor
        Sparse adjacency matrix.

    Returns
    -------
    torch.Tensor
        Updated status tensor.
    """
    squeeze = False
    if status.dim() == 1:
        status = status.unsqueeze(0)
        squeeze = True

    N = status.shape[1]
    n_vax = int(p * N)
    if n_vax == 0:
        return status.squeeze(0) if squeeze else status

    # Compute degree from sparse adjacency
    degrees = torch.sparse.sum(adj, dim=1).to_dense()
    # Indices of top-degree nodes
    _, top_idx = torch.topk(degrees, n_vax)

    status[:, top_idx] = 2

    return status.squeeze(0) if squeeze else status


def friendship_paradox_vaccination(
    status: torch.Tensor,
    p: float,
    adj: torch.Tensor,
) -> torch.Tensor:
    """Friendship-paradox immunization strategy.

    Selects *p * N* random probe nodes, then for each probe vaccinates a
    random neighbour.  This biases vaccination toward high-degree nodes
    without requiring global degree knowledge.

    Parameters
    ----------
    status : torch.Tensor
        Node states ``(n_sims, N)`` or ``(N,)``.
    p : float
        Fraction of probes.
    adj : torch.Tensor
        Sparse adjacency matrix.

    Returns
    -------
    torch.Tensor
        Updated status tensor.
    """
    squeeze = False
    if status.dim() == 1:
        status = status.unsqueeze(0)
        squeeze = True

    n_sims, N = status.shape
    n_vax = int(p * N)
    if n_vax == 0:
        return status.squeeze(0) if squeeze else status

    # Pre-compute adjacency list from sparse tensor
    adj_coalesced = adj.coalesce()
    indices = adj_coalesced.indices()  # (2, nnz)
    rows = indices[0]
    cols = indices[1]

    # Build neighbour offsets per node
    # Sort by row for efficient neighbour lookup
    sorted_order = torch.argsort(rows)
    sorted_rows = rows[sorted_order]
    sorted_cols = cols[sorted_order]

    # Compute the start/end offset for each node's neighbours
    # Using searchsorted for efficient lookup
    node_ids = torch.arange(N, dtype=torch.long)
    starts = torch.searchsorted(sorted_rows, node_ids)
    ends = torch.searchsorted(sorted_rows, node_ids, right=True)
    degrees = ends - starts

    for s in range(n_sims):
        probes = torch.randperm(N)[:n_vax]
        for probe_idx in probes:
            probe = probe_idx.item()
            deg = degrees[probe].item()
            if deg > 0:
                # Pick a random neighbour
                offset = starts[probe].item()
                rand_idx = torch.randint(0, deg, (1,)).item()
                neighbour = sorted_cols[offset + rand_idx].item()
                status[s, neighbour] = 2

    return status.squeeze(0) if squeeze else status
