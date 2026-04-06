# Databricks notebook source
# MAGIC %md
# MAGIC # COVID-19 Italy First Wave — Distributed SEIR-D Calibration Pipeline
# MAGIC
# MAGIC This notebook demonstrates an end-to-end workflow for running
# MAGIC **distributed stochastic SEIR-D simulations** and **ABC-SMC Bayesian
# MAGIC calibration** on a Databricks Spark cluster using the `torchepid`
# MAGIC package.
# MAGIC
# MAGIC ## Pipeline Steps
# MAGIC 1. Load epidemiological data (deaths, mobility, contact matrix, population)
# MAGIC 2. Run a distributed SEIR-D ensemble simulation with `SparkSimulationRunner`
# MAGIC 3. Perform ABC-SMC calibration with `SparkABCSMC`
# MAGIC 4. Write posterior distributions back to Delta Lake
# MAGIC 5. Visualize results

# COMMAND ----------

# MAGIC %pip install torchepid[spark]

# COMMAND ----------

import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt

from torchepid.distributed import SparkSimulationRunner, SparkABCSMC, SparkDataLoader, wmape

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load Data from Delta Tables / Local Files
# MAGIC
# MAGIC `SparkDataLoader` transparently falls back to local CSV/NPZ files
# MAGIC when Delta tables have not been uploaded yet.

# COMMAND ----------

loader = SparkDataLoader(spark, base_path="dbfs:/torchepid/data")

# Contact matrix (16 × 16 age groups)
C_ita = loader.load_contact_matrix(country="italy")

# Population by age group
Nk = loader.load_population(country="italy")

# COVID-19 death time-series
df_deaths = loader.load_covid_deaths(country="italy")
df_deaths["date"] = pd.to_datetime(df_deaths["date"])
df_deaths = df_deaths.loc[df_deaths["date"] <= datetime(2020, 8, 1)]

# Derive new_deaths from total_deaths (the CSV only has total_deaths)
df_deaths["new_deaths"] = df_deaths["total_deaths"].diff()
df_deaths = df_deaths.dropna(subset=["new_deaths"])

# Google Mobility data
df_google = loader.load_google_mobility(country="italy")
df_google["date"] = pd.to_datetime(df_google["date"])
df_google = df_google.loc[
    (df_google["date"] >= df_deaths["date"].min())
    & (df_google["date"] <= df_deaths["date"].max())
]

# National-level mobility reduction
cols = [
    "retail_and_recreation_percent_change_from_baseline",
    "grocery_and_pharmacy_percent_change_from_baseline",
    "transit_stations_percent_change_from_baseline",
    "workplaces_percent_change_from_baseline",
]
df_google_ita = (
    df_google.loc[df_google["sub_region_1"].isna()]
    .groupby("date")[cols]
    .mean()
    .reset_index()
)
df_google_ita["reduction"] = df_google_ita[cols].mean(axis=1)

print(f"Contact matrix shape: {C_ita.shape}")
print(f"Population groups:    {len(Nk)}")
print(f"Death observations:   {len(df_deaths)}")
print(f"Mobility observations:{len(df_google_ita)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Define the SEIR-D Model
# MAGIC
# MAGIC The stochastic age-structured SEIR-D model is the same as in the
# MAGIC original notebook but packaged as a standalone function that Spark
# MAGIC executors can call.

# COMMAND ----------

def get_beta(R0, mu, contact_matrix, Nk):
    """Compute transmission rate beta from R0 and the contact matrix."""
    C_w = contact_matrix.copy()
    for i in range(C_w.shape[0]):
        for j in range(C_w.shape[1]):
            C_w[i, j] = contact_matrix[i, j] * Nk[i] / Nk[j]
    rho = np.linalg.eigvals(C_w).real.max()
    return R0 / rho * mu


def stochastic_seirD_age_structure(
    R0, eps, mu, C, Nk, I0_perc, T, reductions, ifr, Delta
):
    """Stochastic SEIR-D simulation with age-structured contact matrix."""
    I0 = int(np.sum(Nk) * I0_perc)
    nage = len(C)
    S  = np.zeros((T, nage)); E  = np.zeros((T, nage))
    I  = np.zeros((T, nage)); R  = np.zeros((T, nage))
    D0 = np.zeros((T, nage)); D1 = np.zeros((T, nage)); D2 = np.zeros((T, nage))

    beta = get_beta(R0, mu, C, Nk)

    for k in range(nage):
        inf = int(I0 / nage)
        I[0, k] = int(inf / 2)
        E[0, k] = int(inf / 2)
        S[0, k] = Nk[k] - I[0, k] - E[0, k]

    for t in np.arange(1, T, 1):
        S_n, E_n, I_n, R_n = S[t-1].copy(), E[t-1].copy(), I[t-1].copy(), R[t-1].copy()
        D0_n, D1_n, D2_n = D0[t-1].copy(), D1[t-1].copy(), D2[t-1].copy()
        for k in range(nage):
            new_exposed  = np.random.binomial(int(S[t-1, k]),
                                              reductions[t] * beta * np.sum(C[k, :] * I[t-1, :] / Nk))
            new_infect   = np.random.binomial(int(E[t-1, k]), eps)
            leaving_I    = np.random.binomial(int(I[t-1, k]), mu * (1 - ifr[k]) + mu * ifr[k])
            new_recov    = np.random.binomial(leaving_I,
                                              mu * (1 - ifr[k]) / (mu * (1 - ifr[k]) + mu * ifr[k]))
            new_D0       = leaving_I - new_recov
            new_D1       = np.random.binomial(int(D0[t-1, k]), 1.0 / (Delta / 2.0))
            new_D2       = np.random.binomial(int(D1[t-1, k]), 1.0 / (Delta / 2.0))

            S_n[k]  = S[t-1, k]  - new_exposed
            E_n[k]  = E[t-1, k]  + new_exposed - new_infect
            I_n[k]  = I[t-1, k]  + new_infect  - new_recov - new_D0
            R_n[k]  = R[t-1, k]  + new_recov
            D0_n[k] = D0[t-1, k] + new_D0 - new_D1
            D1_n[k] = D1[t-1, k] + new_D1 - new_D2
            D2_n[k] = D2[t-1, k] + new_D2

        S[t], E[t], I[t], R[t] = S_n, E_n, I_n, R_n
        D0[t], D1[t], D2[t] = D0_n, D1_n, D2_n

    return dict(S=S, E=E, I=I, R=R, D0=D0, D1=D1, D2=D2)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Distributed Ensemble Simulation

# COMMAND ----------

# Infection fatality rate by age group (Verity et al.)
ifr = [
    0.00161/100, 0.00161/100, 0.00695/100, 0.00695/100,
    0.0309/100,  0.0309/100,  0.0844/100,  0.0844/100,
    0.161/100,   0.161/100,   0.595/100,   0.595/100,
    1.93/100,    1.93/100,    4.28/100,    6.04/100,
]

simulation_dates = df_deaths["date"].values
reductions = ((1 + df_google_ita["reduction"] / 100) ** 2).values

model_params = dict(
    eps=1.0 / 4.0,
    mu=1.0 / 2.5,
    C=C_ita,
    Nk=Nk,
    T=len(simulation_dates),
    reductions=reductions,
    ifr=ifr,
    Delta=14.0,
    R0=3.0,
    I0_perc=0.001,
)

runner = SparkSimulationRunner(
    spark_session=spark,
    model_fn=stochastic_seirD_age_structure,
    model_params=model_params,
    n_sims=200,      # increase for production runs
    partitions=None,  # auto = sc.defaultParallelism
    use_gpu=False,
)

ensemble = runner.run()
print("Ensemble keys:", list(ensemble.keys()))
print("Shape per compartment:", {k: v.shape for k, v in ensemble.items()})

# COMMAND ----------

# MAGIC %md
# MAGIC ### Plot Ensemble Deaths

# COMMAND ----------

deaths_diff = np.diff(np.sum(ensemble["D2"], axis=2), axis=1)

fig, ax = plt.subplots(figsize=(12, 5))
q025 = np.quantile(deaths_diff, 0.025, axis=0)
q500 = np.quantile(deaths_diff, 0.50,  axis=0)
q975 = np.quantile(deaths_diff, 0.975, axis=0)

ax.fill_between(range(len(q025)), q025, q975, alpha=0.3, label="95% CI")
ax.plot(q500, label="Median", linewidth=2)
ax.scatter(range(len(df_deaths["new_deaths"].values[1:])),
           df_deaths["new_deaths"].values[1:], s=10, color="red", label="Observed")
ax.set_xlabel("Day"); ax.set_ylabel("New Deaths"); ax.legend()
ax.set_title("Distributed SEIR-D Ensemble — New Daily Deaths (Italy)")
plt.tight_layout()
display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Spark ABC-SMC Calibration

# COMMAND ----------

calibration_params = dict(
    eps=1.0 / 4.0,
    mu=1.0 / 2.5,
    C=C_ita,
    Nk=Nk,
    T=len(simulation_dates),
    reductions=reductions,
    ifr=ifr,
)

prior = {
    "R0":      ("uniform", 1.8, 4.0),
    "I0_perc": ("uniform", 0.01 / 100, 0.5 / 100),
    "Delta":   ("uniform", 7.0, 28.0),
}

abc = SparkABCSMC(
    spark_session=spark,
    model_fn=stochastic_seirD_age_structure,
    model_params=calibration_params,
    prior=prior,
    distance_fn=wmape,
    n_sims_per_particle=50,  # increase for production
    use_gpu=False,
    seed=42,
)

observations = df_deaths["new_deaths"].values[1:]

posterior, history = abc.run(
    observations=observations,
    pop_size=100,
    max_populations=10,
    min_epsilon=0.3,
)

print("Calibration history:", history)
print("Posterior shape:", posterior.shape)
posterior.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Write Posterior to Delta Lake

# COMMAND ----------

sdf_posterior = spark.createDataFrame(posterior)
sdf_posterior.write.format("delta").mode("overwrite").save(
    "dbfs:/torchepid/results/covid19_italy_posterior"
)
print("Posterior saved to Delta Lake.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Visualize Posterior Distributions

# COMMAND ----------

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, len(posterior.columns), figsize=(5 * len(posterior.columns), 4))
if len(posterior.columns) == 1:
    axes = [axes]
for ax, col in zip(axes, posterior.columns):
    ax.hist(posterior[col], bins=30, edgecolor="black", alpha=0.7)
    ax.set_title(col)
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
plt.suptitle("ABC-SMC Posterior Distributions", y=1.02)
plt.tight_layout()
display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Convergence Diagnostics

# COMMAND ----------

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history["epsilons"], marker="o")
ax1.set_xlabel("Generation"); ax1.set_ylabel("Epsilon"); ax1.set_title("ABC-SMC Epsilon Schedule")
ax2.plot(history["acceptance_rates"], marker="o", color="tab:orange")
ax2.set_xlabel("Generation"); ax2.set_ylabel("Acceptance Rate"); ax2.set_title("Acceptance Rate per Generation")
plt.tight_layout()
display(fig)
