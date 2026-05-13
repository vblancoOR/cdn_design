# Queueing-Based CDN Design Benchmark Instances

This repository contains the benchmark instances and experimental datasets used in the computational study of the paper:

> **Queueing-Based Content Delivery Network Design**  
> Víctor Blanco and Miguel Martínez-Antón

The benchmark suite is designed for the evaluation of optimization models for Content Delivery Network (CDN) design under congestion-aware queueing dynamics, including both the **Disaggregated Service Regime (DSR)** and the **Integrated Service Regime (ISR)** introduced in the paper, as well as the **Uncongested (UNC)** case.

---

# Repository Contents

The repository includes:

- Synthetic and topology-based CDN benchmark instances.
- Demand generation data.
- Cache-hit probability profiles.
- Spatial information associated with demand points and origin servers.
- Serialized experiment files used in the computational study.
- Aggregated experimental results and tables.

Typical files include:

- `.pkl` serialized experiment instances/results.
- `.csv` topology and demand datasets.
- `.xlsx` aggregated computational results.
- Auxiliary metadata files.

---

# Benchmark Description

The instances model a hierarchical CDN architecture composed of:

- Demand points (users),
- Edge servers,
- Origin servers.

Each demand point generates stochastic requests according to independent Poisson processes, while cache-hit probabilities determine whether requests are processed locally at the edge or require retrieval from the origin layer.

The benchmark instances explicitly incorporate:

- Geographic dispersion,
- Heterogeneous traffic intensities,
- Cache effectiveness variability,
- Queueing congestion effects,
- Propagation-delay structures.

The generated datasets are intended for evaluating:

- CDN location-allocation models,
- Queueing-aware optimization models,
- Mixed-integer conic optimization formulations,
- Congestion-aware infrastructure planning methods.

---

# Instance Generation

The instances were generated from sampled Internet topology data inspired by CAIDA/MIDAR network structures. The generation framework preserves:

- Sparse connectivity patterns,
- Spatial heterogeneity,
- Nonuniform demand distributions,
- Realistic cache-hit probability regimes.

The benchmark family includes instances with different numbers of demand points:

$$
|\mathcal I| \in \{10,20,30,50,80,100,150,200\}.
$$

Different experimental configurations vary according to:

- Number of edge servers,
- Number of origin servers,
- Queueing regime,
- Objective function,
- Congestion parameters,
- Capacity budgets.

---

# Naming Convention

Typical experiment filenames follow the structure:

```text
REGIME_I{I}_J{p}_K{q}_{kappa2}_{beta}_{objective}_rep_{seed}.pkl
