"""Graph generators returning PyTorch sparse tensors."""

from torchepid.graphs.generators import (
    barabasi_albert,
    erdos_renyi,
    watts_strogatz,
)

__all__ = ["erdos_renyi", "barabasi_albert", "watts_strogatz"]
