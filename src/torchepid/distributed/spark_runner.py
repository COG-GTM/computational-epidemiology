"""Distribute PyTorch epidemic simulations across Spark executors."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SparkSimulationRunner:
    """Distribute *N* stochastic simulation runs across Spark executors.

    Each Spark partition imports the model function, optionally moves tensors
    to GPU, and runs a batch of independent stochastic simulations.  Results
    are collected back to the driver and returned as a dictionary of NumPy
    arrays (one key per compartment) or as a :class:`pandas.DataFrame`.

    Parameters
    ----------
    spark_session:
        Active ``SparkSession``.
    model_fn:
        Callable PyTorch / NumPy simulation function.  Must accept keyword
        arguments and return a ``dict[str, np.ndarray]``.
    model_params:
        Fixed keyword arguments forwarded to *model_fn* on every call.
    n_sims:
        Total number of stochastic replications to run.
    partitions:
        Number of Spark partitions.  Defaults to
        ``spark_session.sparkContext.defaultParallelism``.
    use_gpu:
        If ``True``, each executor will attempt to select a CUDA device
        (round-robin across visible GPUs) before running simulations.
    """

    def __init__(
        self,
        spark_session: Any,
        model_fn: Callable[..., Dict[str, np.ndarray]],
        model_params: Dict[str, Any],
        n_sims: int = 1000,
        partitions: Optional[int] = None,
        use_gpu: bool = False,
    ) -> None:
        self.spark = spark_session
        self.model_fn = model_fn
        self.model_params = model_params
        self.n_sims = n_sims
        self.partitions = (
            partitions
            if partitions is not None
            else spark_session.sparkContext.defaultParallelism
        )
        self.use_gpu = use_gpu

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        variable_params: Optional[Dict[str, Any]] = None,
        return_dataframe: bool = False,
    ) -> Union[Dict[str, np.ndarray], pd.DataFrame]:
        """Run distributed simulations.

        Parameters
        ----------
        variable_params:
            Per-run keyword arguments merged with *model_params*.  Each
            value may be a scalar (broadcast) or a list of length *n_sims*
            (one element per simulation).
        return_dataframe:
            If ``True`` return a tidy :class:`pandas.DataFrame` instead of
            a dict of arrays.

        Returns
        -------
        dict or DataFrame
            Aggregated simulation results.
        """
        sc = self.spark.sparkContext

        # Broadcast heavy, read-only data so every executor gets a copy once.
        model_fn_bc = sc.broadcast(self.model_fn)
        model_params_bc = sc.broadcast(self.model_params)
        variable_params_bc = sc.broadcast(variable_params or {})
        use_gpu = self.use_gpu

        n_sims = self.n_sims

        def _run_partition(indices: List[int]) -> List[Dict[str, Any]]:
            """Execute a batch of simulations inside one Spark partition."""
            import numpy as _np  # noqa: F811 – re-import inside executor

            fn = model_fn_bc.value
            fixed = model_params_bc.value
            variable = variable_params_bc.value

            if use_gpu:
                _setup_gpu()

            results: List[Dict[str, Any]] = []
            for idx in indices:
                # Build per-sim params: fixed + per-sim overrides
                params = dict(fixed)
                for key, val in variable.items():
                    if isinstance(val, (list, _np.ndarray)) and len(val) == n_sims:
                        params[key] = val[idx]
                    else:
                        params[key] = val
                sim_result = fn(**params)
                results.append(
                    {k: v.tolist() if isinstance(v, _np.ndarray) else v for k, v in sim_result.items()}
                )
            return results

        rdd = sc.parallelize(range(n_sims), self.partitions)
        raw_results: List[Dict[str, Any]] = (
            rdd.mapPartitions(lambda it: _run_partition(list(it))).collect()
        )

        # Unpack into arrays keyed by compartment name.
        aggregated = _aggregate_results(raw_results)

        if return_dataframe:
            return _results_to_dataframe(aggregated)
        return aggregated

    def run_ensemble_summary(
        self,
        variable_params: Optional[Dict[str, Any]] = None,
        quantiles: Optional[List[float]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Run simulations and return quantile summaries per compartment.

        Parameters
        ----------
        variable_params:
            Forwarded to :meth:`run`.
        quantiles:
            List of quantile levels (default ``[0.025, 0.25, 0.5, 0.75, 0.975]``).

        Returns
        -------
        dict
            Mapping from compartment name to a DataFrame with one column per
            quantile.
        """
        if quantiles is None:
            quantiles = [0.025, 0.25, 0.5, 0.75, 0.975]

        raw = self.run(variable_params=variable_params, return_dataframe=False)
        summaries: Dict[str, pd.DataFrame] = {}
        for key, arr in raw.items():
            # arr shape: (n_sims, T, ...) – compute quantiles over axis 0
            q_values = np.quantile(arr, quantiles, axis=0)
            cols = {str(q): q_values[i] for i, q in enumerate(quantiles)}
            cols["mean"] = np.mean(arr, axis=0)
            summaries[key] = pd.DataFrame(cols)
        return summaries


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _setup_gpu() -> None:
    """Select a CUDA device on the executor (round-robin by task)."""
    try:
        import torch

        if torch.cuda.is_available():
            # Use the Spark partition index modulo device count for simple
            # round-robin allocation.
            from pyspark import TaskContext

            ctx = TaskContext.get()
            device_id = (ctx.partitionId() if ctx is not None else 0) % torch.cuda.device_count()
            torch.cuda.set_device(device_id)
            logger.info("Executor using CUDA device %d", device_id)
    except ImportError:
        pass


def _aggregate_results(
    raw_results: List[Dict[str, Any]],
) -> Dict[str, np.ndarray]:
    """Stack per-simulation dicts into arrays keyed by compartment."""
    if not raw_results:
        return {}
    keys = raw_results[0].keys()
    aggregated: Dict[str, np.ndarray] = {}
    for k in keys:
        aggregated[k] = np.array([r[k] for r in raw_results])
    return aggregated


def _results_to_dataframe(
    aggregated: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Convert aggregated arrays into a tidy DataFrame.

    Each row represents one (simulation, time-step) pair.  The DataFrame
    contains columns ``sim_id``, ``time_step``, and one column per
    compartment.
    """
    if not aggregated:
        return pd.DataFrame()

    first_key = next(iter(aggregated))
    n_sims, n_steps = aggregated[first_key].shape[:2]

    records: Dict[str, Any] = {
        "sim_id": np.repeat(np.arange(n_sims), n_steps),
        "time_step": np.tile(np.arange(n_steps), n_sims),
    }
    for key, arr in aggregated.items():
        # If array is 2-D (sims × time) flatten directly; if 3-D
        # (sims × time × age) sum over the last axis for the tidy view.
        if arr.ndim == 2:
            records[key] = arr.flatten()
        else:
            records[key] = arr.reshape(n_sims * n_steps, -1).sum(axis=-1)
    return pd.DataFrame(records)
