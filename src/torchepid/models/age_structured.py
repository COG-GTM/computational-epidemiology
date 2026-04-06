"""Age-structured epidemic models implemented with PyTorch tensors.

Ported from:
- notebooks/covid-19/code/covid-19_model_solution.ipynb
- notebooks/epydemix/epydemix_solution.ipynb
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# get_beta — compute transmission rate from R0
# ---------------------------------------------------------------------------

def get_beta(
    R0: float,
    mu: float,
    Nk: Tensor,
    C: Tensor,
) -> float:
    """Compute the transmission rate *beta* from *R0*.

    Uses the spectral radius of the next-generation matrix:
        C_tilde[i, j] = C[i, j] * Nk[i] / Nk[j]
        beta = R0 / rho(C_tilde) * mu

    Parameters
    ----------
    R0 : float
        Basic reproduction number.
    mu : float
        Recovery rate.
    Nk : Tensor
        Population counts per age group (1-D).
    C : Tensor
        Contact matrix (2-D, shape ``(nage, nage)``).

    Returns
    -------
    beta : float
        Transmission rate.
    """
    C = C.to(torch.float64)
    Nk = Nk.to(torch.float64)

    nage = C.shape[0]
    C_weighted = C.clone()
    for i in range(nage):
        for j in range(nage):
            C_weighted[i, j] = C[i, j] * Nk[i] / Nk[j]

    eigvals = torch.linalg.eig(C_weighted).eigenvalues
    rho = eigvals.real.max().item()
    return R0 / rho * mu


# ---------------------------------------------------------------------------
# Stochastic SEIR-D with age structure
# ---------------------------------------------------------------------------

def stochastic_seirD_age_structure(
    R0: float,
    eps: float,
    mu: float,
    C: Tensor,
    Nk: Tensor,
    I0_perc: float,
    T: int,
    reductions: Tensor,
    ifr: Tensor,
    Delta: float,
) -> Dict[str, Tensor]:
    """Simulate the stochastic SEIR-D model with age structure.

    Parameters
    ----------
    R0 : float
        Basic reproduction number.
    eps : float
        Inverse incubation period (E -> I rate).
    mu : float
        Recovery rate.
    C : Tensor
        Contact matrix, shape ``(nage, nage)``.
    Nk : Tensor
        Population per age group, shape ``(nage,)``.
    I0_perc : float
        Fraction of the total population initially infected.
    T : int
        Number of time steps to simulate.
    reductions : Tensor
        Contact-reduction multiplier per time step, shape ``(T,)``.
    ifr : Tensor
        Infection fatality rate per age group, shape ``(nage,)``.
    Delta : float
        Deaths delay (days).

    Returns
    -------
    dict
        Dictionary with keys ``S``, ``E``, ``I``, ``R``, ``D0``, ``D1``,
        ``D2``, each a Tensor of shape ``(T, nage)``.
    """
    C = C.to(torch.float64)
    Nk = Nk.to(torch.float64)
    reductions = reductions.to(torch.float64)
    ifr = ifr.to(torch.float64)

    beta = get_beta(R0, mu, Nk, C)
    I0 = int(Nk.sum().item() * I0_perc)
    nage = C.shape[0]

    S = torch.zeros(T, nage, dtype=torch.float64)
    E = torch.zeros(T, nage, dtype=torch.float64)
    I = torch.zeros(T, nage, dtype=torch.float64)
    R = torch.zeros(T, nage, dtype=torch.float64)
    D0 = torch.zeros(T, nage, dtype=torch.float64)
    D1 = torch.zeros(T, nage, dtype=torch.float64)
    D2 = torch.zeros(T, nage, dtype=torch.float64)

    # initialise compartments
    for k in range(nage):
        inf = int(I0 / nage)
        I[0, k] = float(int(inf / 2))
        E[0, k] = float(int(inf / 2))
        S[0, k] = Nk[k] - I[0, k] - E[0, k]

    # simulate
    for t in range(1, T):
        S_next = S[t - 1].clone()
        E_next = E[t - 1].clone()
        I_next = I[t - 1].clone()
        R_next = R[t - 1].clone()
        D0_next = D0[t - 1].clone()
        D1_next = D1[t - 1].clone()
        D2_next = D2[t - 1].clone()

        for k in range(nage):
            force_of_infection = reductions[t] * beta * (C[k, :] * I[t - 1, :] / Nk).sum()
            p_exposed = force_of_infection.clamp(0.0, 1.0)
            new_exposed_k = torch.distributions.Binomial(
                total_count=S[t - 1, k], probs=p_exposed
            ).sample()

            new_infectious_k = torch.distributions.Binomial(
                total_count=E[t - 1, k],
                probs=torch.as_tensor(eps, dtype=torch.float64).clamp(0.0, 1.0),
            ).sample()

            leaving_rate = mu * (1.0 - ifr[k]) + mu * ifr[k]
            leaving_rate_clamped = min(leaving_rate, 1.0)
            leaving_I_k = torch.distributions.Binomial(
                total_count=I[t - 1, k],
                probs=torch.as_tensor(leaving_rate_clamped, dtype=torch.float64),
            ).sample()

            if leaving_I_k > 0:
                p_recover = mu * (1.0 - ifr[k]) / (mu * (1.0 - ifr[k]) + mu * ifr[k])
                new_recovered_k = torch.distributions.Binomial(
                    total_count=leaving_I_k,
                    probs=torch.as_tensor(p_recover, dtype=torch.float64).clamp(0.0, 1.0),
                ).sample()
            else:
                new_recovered_k = torch.tensor(0.0, dtype=torch.float64)

            new_D0_k = leaving_I_k - new_recovered_k

            p_d1 = min(1.0 / (Delta / 2.0), 1.0)
            new_D1_k = torch.distributions.Binomial(
                total_count=D0[t - 1, k],
                probs=torch.as_tensor(p_d1, dtype=torch.float64),
            ).sample()
            new_D2_k = torch.distributions.Binomial(
                total_count=D1[t - 1, k],
                probs=torch.as_tensor(p_d1, dtype=torch.float64),
            ).sample()

            S_next[k] = S[t - 1, k] - new_exposed_k
            E_next[k] = E[t - 1, k] + new_exposed_k - new_infectious_k
            I_next[k] = I[t - 1, k] + new_infectious_k - new_recovered_k - new_D0_k
            R_next[k] = R[t - 1, k] + new_recovered_k
            D0_next[k] = D0[t - 1, k] + new_D0_k - new_D1_k
            D1_next[k] = D1[t - 1, k] + new_D1_k - new_D2_k
            D2_next[k] = D2[t - 1, k] + new_D2_k

        S[t] = S_next
        E[t] = E_next
        I[t] = I_next
        R[t] = R_next
        D0[t] = D0_next
        D1[t] = D1_next
        D2[t] = D2_next

    return dict(S=S, E=E, I=I, R=R, D0=D0, D1=D1, D2=D2)


# ---------------------------------------------------------------------------
# EpiModel — epydemix-style transition-based engine
# ---------------------------------------------------------------------------

class EpiModel:
    """A flexible, transition-based epidemic model engine.

    Ported from the ``epydemix`` notebook pattern. Users define compartments,
    add mediated or spontaneous transitions, and run stochastic simulations
    using PyTorch tensors.

    Example
    -------
    >>> model = EpiModel(compartments=["S", "E", "I", "R"])
    >>> model.add_transition("S", "E", rate=0.04, mediated_by="I")
    >>> model.add_transition("E", "I", rate=1/5)
    >>> model.add_transition("I", "R", rate=1/7)
    >>> results = model.run_simulations(N=100000, I0=100, T=180, Nsim=50)
    """

    def __init__(self, compartments: List[str]) -> None:
        self.compartments = list(compartments)
        self._transitions: List[Dict] = []

    def add_transition(
        self,
        source: str,
        target: str,
        rate: float,
        mediated_by: Optional[str] = None,
    ) -> None:
        """Add a transition rule.

        Parameters
        ----------
        source : str
            Compartment that individuals leave.
        target : str
            Compartment that individuals enter.
        rate : float
            Per-capita transition rate.
        mediated_by : str or None
            If not ``None``, the transition is *mediated* — its probability
            depends on the fraction in the ``mediated_by`` compartment
            (frequency-dependent transmission via a contact matrix when
            available). If ``None``, the transition is *spontaneous*.
        """
        self._transitions.append(
            dict(source=source, target=target, rate=rate, mediated_by=mediated_by)
        )

    # --------------------------------------------------------------------- #

    def run_simulations(
        self,
        N: int,
        I0: int,
        T: int,
        Nsim: int = 1,
        C: Optional[Tensor] = None,
        Nk: Optional[Tensor] = None,
        seed_compartment: str = "I",
        dt: float = 1.0,
    ) -> Dict[str, Tensor]:
        """Run stochastic simulations.

        Parameters
        ----------
        N : int
            Total population.
        I0 : int
            Initial number of individuals in *seed_compartment*.
        T : int
            Number of time steps.
        Nsim : int
            Number of independent stochastic realisations.
        C : Tensor or None
            Contact matrix (``(nage, nage)``). If ``None``, a homogeneous
            population (single age group, identity contact) is assumed.
        Nk : Tensor or None
            Population per age group. Required when ``C`` is given.
        seed_compartment : str
            The compartment that receives the initial seed (default ``"I"``).
        dt : float
            Time step.

        Returns
        -------
        results : dict[str, Tensor]
            Mapping from compartment name to a Tensor of shape
            ``(Nsim, T, nage)``.
        """
        if C is None:
            C = torch.ones(1, 1, dtype=torch.float64)
            Nk = torch.tensor([float(N)], dtype=torch.float64)
        else:
            C = C.to(torch.float64)
            Nk = Nk.to(torch.float64)  # type: ignore[union-attr]

        nage = C.shape[0]
        comp_idx = {name: i for i, name in enumerate(self.compartments)}
        ncomp = len(self.compartments)

        all_results: Dict[str, List[Tensor]] = {c: [] for c in self.compartments}

        for _ in range(Nsim):
            state = torch.zeros(T, ncomp, nage, dtype=torch.float64)

            # Initialise susceptible and seed compartment
            s_idx = comp_idx.get("S", 0)
            seed_idx = comp_idx[seed_compartment]
            for k in range(nage):
                seed_k = int(I0 / nage) if nage > 1 else I0
                state[0, seed_idx, k] = float(seed_k)
                state[0, s_idx, k] = Nk[k] - float(seed_k)

            for t in range(1, T):
                current = state[t - 1].clone()
                deltas = torch.zeros(ncomp, nage, dtype=torch.float64)

                for tr in self._transitions:
                    src = comp_idx[tr["source"]]
                    tgt = comp_idx[tr["target"]]
                    rate = tr["rate"]

                    for k in range(nage):
                        if tr["mediated_by"] is not None:
                            med_idx = comp_idx[tr["mediated_by"]]
                            foi = rate * (C[k, :] * current[med_idx, :] / Nk).sum() * dt
                            prob = foi.clamp(0.0, 1.0)
                        else:
                            prob = torch.tensor(rate * dt, dtype=torch.float64).clamp(0.0, 1.0)

                        count = current[src, k] + deltas[src, k]
                        count = count.clamp(min=0.0)
                        n_move = torch.distributions.Binomial(
                            total_count=count, probs=prob
                        ).sample()
                        deltas[src, k] -= n_move
                        deltas[tgt, k] += n_move

                state[t] = current + deltas

            for c_name, c_i in comp_idx.items():
                all_results[c_name].append(state[:, c_i, :])

        return {c: torch.stack(v) for c, v in all_results.items()}
