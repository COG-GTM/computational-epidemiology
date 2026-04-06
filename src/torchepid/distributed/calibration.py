"""Spark-distributed Approximate Bayesian Computation – Sequential Monte Carlo.

This module replaces ``pyabc.ABCSMC`` + ``MulticoreEvalParallelSampler`` with a
Spark-native implementation so that calibration workloads can scale out on
Databricks clusters (CPU or GPU).
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Distance metrics
# ------------------------------------------------------------------

def _default_summary_fn(result: Dict[str, np.ndarray]) -> np.ndarray:
    """Default summary: daily new deaths from the D2 compartment."""
    return np.diff(np.sum(result["D2"], axis=1))


def wmape(sim_data: np.ndarray, actual_data: np.ndarray) -> float:
    """Weighted Mean Absolute Percentage Error.

    Parameters
    ----------
    sim_data:
        Simulated summary statistic (1-D array).
    actual_data:
        Observed summary statistic (1-D array).

    Returns
    -------
    float
        WMAPE distance.
    """
    denom = np.sum(np.abs(actual_data))
    if denom == 0:
        return float("inf")
    return float(np.sum(np.abs(actual_data - sim_data)) / denom)


# ------------------------------------------------------------------
# Prior helpers
# ------------------------------------------------------------------

def _sample_from_prior(
    prior: Dict[str, Tuple[str, ...]],
    size: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Draw *size* independent samples from a simple prior specification.

    Parameters
    ----------
    prior:
        ``{name: (dist_type, *args)}`` where *dist_type* is one of
        ``"uniform"`` or ``"normal"``.
    size:
        Number of samples.
    rng:
        NumPy random generator.

    Returns
    -------
    DataFrame
        One row per sample, one column per parameter.
    """
    samples: Dict[str, np.ndarray] = {}
    for name, spec in prior.items():
        dist_type = spec[0]
        if dist_type == "uniform":
            low, high = float(spec[1]), float(spec[2])
            samples[name] = rng.uniform(low, high, size=size)
        elif dist_type == "normal":
            mu, sigma = float(spec[1]), float(spec[2])
            samples[name] = rng.normal(mu, sigma, size=size)
        else:
            raise ValueError(f"Unsupported prior distribution: {dist_type}")
    return pd.DataFrame(samples)


def _perturb_particles(
    particles: pd.DataFrame,
    weights: np.ndarray,
    size: int,
    rng: np.random.Generator,
    prior: Dict[str, Tuple[str, ...]],
) -> pd.DataFrame:
    """Resample accepted particles with a Gaussian perturbation kernel.

    Parameters
    ----------
    particles:
        Accepted parameter samples from the previous generation.
    weights:
        Normalised importance weights (same length as *particles*).
    size:
        Number of new proposals to draw.
    rng:
        NumPy random generator.
    prior:
        Prior specification used to clip proposals into support.

    Returns
    -------
    DataFrame
        New proposals.
    """
    # Weighted resampling
    indices = rng.choice(len(particles), size=size, replace=True, p=weights)
    proposals = particles.iloc[indices].copy().reset_index(drop=True)

    # Twice-the-weighted-covariance rule-of-thumb kernel
    cov = 2.0 * np.cov(particles.values, rowvar=False, aweights=weights)
    if cov.ndim == 0:
        cov = np.array([[cov]])

    perturbations = rng.multivariate_normal(
        mean=np.zeros(len(particles.columns)),
        cov=cov,
        size=size,
    )
    proposals.iloc[:, :] = proposals.values + perturbations

    # Clip to prior support
    for col_idx, (name, spec) in enumerate(prior.items()):
        if spec[0] == "uniform":
            low, high = float(spec[1]), float(spec[2])
            proposals.iloc[:, col_idx] = proposals.iloc[:, col_idx].clip(low, high)

    return proposals


# ------------------------------------------------------------------
# Main calibration class
# ------------------------------------------------------------------

class SparkABCSMC:
    """Spark-distributed Approximate Bayesian Computation – SMC.

    This class distributes simulation workloads across Spark executors
    via ``mapPartitions`` and implements the standard ABC-SMC algorithm
    (Toni et al., 2009) with adaptive epsilon schedule.

    Parameters
    ----------
    spark_session:
        Active ``SparkSession``.
    model_fn:
        PyTorch / NumPy simulation function returning
        ``dict[str, np.ndarray]``.
    model_params:
        Fixed keyword arguments forwarded to *model_fn*.
    prior:
        ``{name: (dist_type, *args)}`` – e.g.
        ``{"R0": ("uniform", 1.8, 4.0)}``.
    distance_fn:
        ``(sim_summary, obs_summary) -> float``.
    n_sims_per_particle:
        Number of stochastic simulations averaged for each parameter
        proposal before computing the distance.
    use_gpu:
        Attempt to use CUDA on executors.
    seed:
        Random seed for reproducibility.
    summary_fn:
        Optional function transforming raw model output into the summary
        statistic compared to *observations*.  Defaults to
        ``lambda r: np.diff(np.sum(r["D2"], axis=1))``.
    """

    def __init__(
        self,
        spark_session: Any,
        model_fn: Callable[..., Dict[str, np.ndarray]],
        model_params: Dict[str, Any],
        prior: Dict[str, Tuple[str, ...]],
        distance_fn: Callable[[np.ndarray, np.ndarray], float],
        n_sims_per_particle: int = 100,
        use_gpu: bool = False,
        seed: int = 42,
        summary_fn: Optional[Callable[[Dict[str, np.ndarray]], np.ndarray]] = None,
    ) -> None:
        self.spark = spark_session
        self.model_fn = model_fn
        self.model_params = model_params
        self.prior = prior
        self.distance_fn = distance_fn
        self.n_sims_per_particle = n_sims_per_particle
        self.use_gpu = use_gpu
        self.rng = np.random.default_rng(seed)
        self.summary_fn: Callable[[Dict[str, np.ndarray]], np.ndarray] = (
            summary_fn
            if summary_fn is not None
            else _default_summary_fn
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        observations: np.ndarray,
        pop_size: int = 100,
        max_populations: int = 10,
        min_epsilon: float = 0.1,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Execute ABC-SMC calibration distributed across Spark.

        Algorithm
        ---------
        1. Sample parameters from the prior.
        2. Broadcast parameters to executors.
        3. Each executor runs simulations for assigned particles via
           ``mapPartitions``.
        4. Compute distance metrics per partition.
        5. Collect results, accept/reject particles based on *epsilon*.
        6. Resample accepted particles with perturbation kernel.
        7. Repeat until convergence or *max_populations* reached.

        Parameters
        ----------
        observations:
            Observed summary statistic (1-D array).
        pop_size:
            Number of parameter proposals per generation.
        max_populations:
            Maximum ABC-SMC generations.
        min_epsilon:
            Stop early if epsilon falls below this threshold.

        Returns
        -------
        posterior : DataFrame
            Accepted parameter samples from the final generation.
        history : dict
            ``{"run_id", "epsilons", "acceptance_rates", "n_generations"}``.
        """
        run_id = str(uuid.uuid4())
        logger.info("ABC-SMC run %s – pop_size=%d, max_pop=%d", run_id, pop_size, max_populations)

        sc = self.spark.sparkContext
        model_fn_bc = sc.broadcast(self.model_fn)
        model_params_bc = sc.broadcast(self.model_params)
        obs_bc = sc.broadcast(observations)
        distance_fn_bc = sc.broadcast(self.distance_fn)
        summary_fn_local = self.summary_fn
        n_sims = self.n_sims_per_particle
        use_gpu = self.use_gpu

        epsilons: List[float] = []
        acceptance_rates: List[float] = []

        if max_populations < 1:
            raise ValueError("max_populations must be >= 1")

        # Generation 0 – sample from prior
        proposals = _sample_from_prior(self.prior, size=pop_size, rng=self.rng)
        accepted_particles = proposals  # fallback if loop exits without accepting
        weights: Optional[np.ndarray] = None  # uniform for gen-0

        for gen in range(max_populations):
            proposals_list = proposals.to_dict(orient="records")
            proposals_bc = sc.broadcast(proposals_list)

            # Distribute particles across Spark partitions
            rdd = sc.parallelize(range(len(proposals_list)), numSlices=min(len(proposals_list), sc.defaultParallelism))

            def _evaluate_partition(indices: List[int]) -> List[Tuple[int, float, List[float]]]:
                """Run simulations for a batch of particles."""
                import numpy as _np  # noqa: F811

                fn = model_fn_bc.value
                fixed = model_params_bc.value
                obs = obs_bc.value
                dist_fn = distance_fn_bc.value
                s_fn = summary_fn_local
                props = proposals_bc.value

                if use_gpu:
                    try:
                        import torch
                        if torch.cuda.is_available():
                            from pyspark import TaskContext
                            ctx = TaskContext.get()
                            dev = (ctx.partitionId() if ctx else 0) % torch.cuda.device_count()
                            torch.cuda.set_device(dev)
                    except ImportError:
                        pass

                out: List[Tuple[int, float, List[float]]] = []
                for idx in indices:
                    p = props[idx]
                    summaries = []
                    for _ in range(n_sims):
                        result = fn(**p, **fixed)
                        summaries.append(s_fn(result))
                    median_summary = _np.median(summaries, axis=0)
                    dist = dist_fn(median_summary, obs)
                    out.append((idx, float(dist), median_summary.tolist()))
                return out

            partition_results = (
                rdd.mapPartitions(lambda it: _evaluate_partition(list(it))).collect()
            )

            # Sort by particle index to align with proposals
            partition_results.sort(key=lambda x: x[0])
            distances = np.array([r[1] for r in partition_results])

            # Adaptive epsilon: median of distances
            epsilon = float(np.median(distances))
            epsilon = max(epsilon, min_epsilon)
            epsilons.append(epsilon)

            # Accept particles with distance <= epsilon
            accept_mask = distances <= epsilon
            n_accepted = int(accept_mask.sum())
            acceptance_rates.append(n_accepted / len(distances))

            accepted_particles = proposals.iloc[accept_mask].reset_index(drop=True)

            logger.info(
                "Gen %d: epsilon=%.4f, accepted=%d/%d (%.1f%%)",
                gen, epsilon, n_accepted, len(distances),
                100.0 * n_accepted / len(distances),
            )

            # Check convergence
            if epsilon <= min_epsilon:
                logger.info("Reached min_epsilon=%.4f at generation %d", min_epsilon, gen)
                proposals_bc.unpersist()
                break

            if n_accepted < 2:
                logger.warning("Too few accepted particles (%d) – stopping.", n_accepted)
                proposals_bc.unpersist()
                break

            # Compute uniform weights for accepted set (importance weights
            # would be used in a full implementation with proposal density
            # correction; here we use uniform for simplicity).
            w = np.ones(n_accepted) / n_accepted

            # Perturb for next generation
            proposals = _perturb_particles(
                accepted_particles, w, size=pop_size, rng=self.rng, prior=self.prior,
            )
            weights = w

            # Unpersist broadcast variables to free executor memory
            proposals_bc.unpersist()

        # Clean up remaining broadcasts
        model_fn_bc.unpersist()
        model_params_bc.unpersist()
        obs_bc.unpersist()
        distance_fn_bc.unpersist()

        history = {
            "run_id": run_id,
            "epsilons": epsilons,
            "acceptance_rates": acceptance_rates,
            "n_generations": len(epsilons),
        }
        return accepted_particles, history
