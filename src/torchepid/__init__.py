"""torchepid — PyTorch-based computational epidemiology library."""

from torchepid.models.compartmental import (
    si_model,
    sis_model,
    sir_model,
    chain_binomial_sir,
    sir_model_ode,
    seir_model,
    sir_model_demography_ode,
)
from torchepid.models.age_structured import (
    stochastic_seirD_age_structure,
    get_beta,
    EpiModel,
)

__all__ = [
    "si_model",
    "sis_model",
    "sir_model",
    "chain_binomial_sir",
    "sir_model_ode",
    "seir_model",
    "sir_model_demography_ode",
    "stochastic_seirD_age_structure",
    "get_beta",
    "EpiModel",
]
