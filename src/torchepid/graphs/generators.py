"""Graph generators returning ``torch.sparse_coo_tensor`` adjacency matrices."""

from __future__ import annotations

from typing import Optional

import torch


def _symmetric_sparse_adj(
    edges_i: torch.Tensor,
    edges_j: torch.Tensor,
    n: int,
) -> torch.Tensor:
    """Build a symmetric sparse adjacency matrix from directed edge lists.

    Concatenates (i→j) and (j→i), removes duplicate edges, and returns a
    coalesced ``torch.sparse_coo_tensor`` of shape ``(n, n)`` with float
    values of 1.
    """
    row = torch.cat([edges_i, edges_j])
    col = torch.cat([edges_j, edges_i])
    indices = torch.stack([row, col])
    values = torch.ones(indices.shape[1])
    adj = torch.sparse_coo_tensor(indices, values, size=(n, n))
    return adj.coalesce()


# ------------------------------------------------------------------ #
# Erdos-Renyi random graph                                           #
# ------------------------------------------------------------------ #


def erdos_renyi(
    n: int,
    p: float,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Generate an Erdos-Renyi random graph as a sparse adjacency matrix.

    Each undirected edge ``(i, j)`` with ``i < j`` is included independently
    with probability *p*.

    Parameters
    ----------
    n : int
        Number of nodes.
    p : float
        Edge probability in ``[0, 1]``.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    torch.Tensor
        Sparse COO adjacency matrix of shape ``(n, n)``.
    """
    if seed is not None:
        torch.manual_seed(seed)

    # Generate upper-triangle indices and sample edges
    num_possible = n * (n - 1) // 2
    # For very large graphs, generate edges in blocks to avoid OOM
    if num_possible == 0:
        return torch.sparse_coo_tensor(
            torch.zeros(2, 0, dtype=torch.long),
            torch.zeros(0),
            size=(n, n),
        ).coalesce()

    mask = torch.rand(num_possible) < p
    # Convert flat indices to (i, j) upper-triangle pairs
    flat_idx = torch.arange(num_possible, dtype=torch.long)[mask]
    if flat_idx.numel() == 0:
        return torch.sparse_coo_tensor(
            torch.zeros(2, 0, dtype=torch.long),
            torch.zeros(0),
            size=(n, n),
        ).coalesce()

    # Map flat index k -> (i, j) where i < j
    # k = i*n - i*(i+1)/2 + j - i - 1  (for upper triangle)
    # Using the inverse mapping:
    rows = n - 2 - torch.floor(
        torch.sqrt(-8.0 * flat_idx.float() + 4 * n * (n - 1) - 7) / 2.0 - 0.5
    ).long()
    cols = (
        flat_idx
        + rows
        + 1
        - n * (n - 1) // 2
        + (n - rows) * ((n - rows) - 1) // 2
    )

    return _symmetric_sparse_adj(rows, cols, n)


# ------------------------------------------------------------------ #
# Barabasi-Albert preferential attachment                            #
# ------------------------------------------------------------------ #


def barabasi_albert(
    n: int,
    m: int,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Generate a Barabasi-Albert preferential-attachment graph.

    Starts with a fully-connected clique of ``m + 1`` nodes. Each new node
    connects to *m* existing nodes chosen with probability proportional to
    their current degree.

    Parameters
    ----------
    n : int
        Total number of nodes (must be > m).
    m : int
        Number of edges each new node creates.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    torch.Tensor
        Sparse COO adjacency matrix of shape ``(n, n)``.
    """
    if seed is not None:
        torch.manual_seed(seed)

    if n <= m:
        raise ValueError("n must be greater than m")

    # Repeated-node list for O(1) preferential-attachment sampling.
    # Each endpoint of every edge appears once → sampling uniformly from
    # this list is proportional to degree.
    repeated_nodes: list[int] = []

    # Start with a complete graph on (m+1) nodes
    src_list: list[int] = []
    dst_list: list[int] = []
    for i in range(m + 1):
        for j in range(i + 1, m + 1):
            src_list.append(i)
            dst_list.append(j)
            repeated_nodes.append(i)
            repeated_nodes.append(j)

    # Grow the graph
    for new_node in range(m + 1, n):
        # Pick m distinct targets proportional to degree
        targets: set[int] = set()
        while len(targets) < m:
            idx = torch.randint(0, len(repeated_nodes), (1,)).item()
            targets.add(repeated_nodes[idx])

        for t in targets:
            src_list.append(new_node)
            dst_list.append(t)
            repeated_nodes.append(new_node)
            repeated_nodes.append(t)

    edges_i = torch.tensor(src_list, dtype=torch.long)
    edges_j = torch.tensor(dst_list, dtype=torch.long)
    return _symmetric_sparse_adj(edges_i, edges_j, n)


# ------------------------------------------------------------------ #
# Watts-Strogatz small-world graph                                   #
# ------------------------------------------------------------------ #


def watts_strogatz(
    n: int,
    k: int,
    p: float,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Generate a Watts-Strogatz small-world graph.

    Starts with a ring lattice where each node is connected to its *k*
    nearest neighbours (k/2 on each side). Then each edge is rewired with
    probability *p*.

    Parameters
    ----------
    n : int
        Number of nodes.
    k : int
        Each node is joined with its *k* nearest neighbours in a ring
        topology.  Must be even.
    p : float
        Rewiring probability in ``[0, 1]``.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    torch.Tensor
        Sparse COO adjacency matrix of shape ``(n, n)``.
    """
    if seed is not None:
        torch.manual_seed(seed)

    if k % 2 != 0:
        raise ValueError("k must be even")

    half_k = k // 2
    # Build ring lattice edges (only i < j direction initially tracked for
    # rewiring, but we store all directed pairs to make rewiring simpler)
    edge_set: set[tuple[int, int]] = set()
    for i in range(n):
        for j_off in range(1, half_k + 1):
            j = (i + j_off) % n
            u, v = (min(i, j), max(i, j))
            edge_set.add((u, v))

    # Rewire
    # Iterate over the original ring edges in a deterministic order
    original_edges = sorted(edge_set)
    for u, v in original_edges:
        if torch.rand(1).item() < p:
            # Remove the old edge and add a new one
            edge_set.discard((u, v))
            # Choose a new target for u (avoid self-loop and existing edges)
            attempts = 0
            while attempts < n:
                w = torch.randint(0, n, (1,)).item()
                if w != u:
                    uw = (min(u, w), max(u, w))
                    if uw not in edge_set:
                        edge_set.add(uw)
                        break
                attempts += 1
            else:
                # Could not find a valid rewiring target; keep original edge
                edge_set.add((u, v))

    src_list = [e[0] for e in edge_set]
    dst_list = [e[1] for e in edge_set]
    edges_i = torch.tensor(src_list, dtype=torch.long)
    edges_j = torch.tensor(dst_list, dtype=torch.long)
    return _symmetric_sparse_adj(edges_i, edges_j, n)
