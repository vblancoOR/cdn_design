# Queueing-Based CDN Design: Code and Instances

This repository contains the code, the benchmark instances, and the experiments of the paper:

> **Mixed-Integer Conic Optimization for Queueing-Based Content Delivery Network Design**  
> Víctor Blanco and Miguel Martínez-Antón

The benchmark suite is designed for the evaluation of optimization models for Content Delivery Network (CDN) design under congestion-aware queueing dynamics, including both the **Disaggregated Service Regime (DSR)** and the **Integrated Service Regime (ISR)** introduced in the paper, as well as the **Uncongested (UNC)** case.

---

# Repository Contents

- The code of the models, the heuristic, the experiments, and the tables (see the two sections below).
- The processed instances (`data/instances/`): demand points, origin servers, demand intensities, and cache-hit probabilities, built from CAIDA topology data.
- The results of the experiments of the current version, in `results/new/` (one JSON line per run), once they are run.

**Previous version.** The files of the first submission (solution of each run in `.pkl` files and aggregated results in `cdn_results.xlsx`) were obtained with the previous model, and they are kept in the tag [`v1-first-submission`](https://github.com/vblancoOR/cdn_design/tree/v1-first-submission).

---

# Folder Structure

| Folder | Contents |
|---|---|
| `src/` | Library: data structures (`cdn_class.py`), instances (`cdn_data.py`), MOSEK model (`cdn_model2.py`), plots (`cdn_plot.py`), and folder paths (`cdn_paths.py`) |
| `src/instance_generation/` | Scripts that build the instances from the CAIDA data |
| `experiments/` | Configuration (`cdn_experiments.py`) and runners: one edge server (`cdn_exp.py`), several edge servers (`cdn_exp10.py`) |
| `tests/` | `ToyExample.ipynb`: small instance under DSR, ISR, and UNC |
| `analysis/` | Scripts and notebooks for merging results, tables, and figures |
| `data/instances/` | Processed instances |
| `results/new/` | Results of the experiments of the current version, and tables (`results/new/tables/`) |

The scripts and notebooks of the previous version (`cdn_model2.py`, `cdn_exp*.py`, and the notebooks in `analysis/`) read and write `results/raw/`, `results/merged/`, `results/solutions/`, `results/tables/`, and `results/figures/`, which are not included (see the tag above). All the paths are defined in `src/cdn_paths.py`, so the code can be run from any folder.

The raw CAIDA files are not included because of their size. They are the node, AS, and geolocation files of the MIDAR-IFF topology of the CAIDA Macroscopic Internet Topology Data Kit (ITDK), `midar-iff.nodes.bz2`, `midar-iff.nodes.as.bz2`, and `midar-iff.nodes.geo.bz2`, available from CAIDA (https://www.caida.org/catalog/datasets/internet-topology-data-kit/). The scripts in `src/instance_generation/` expect them in `data/raw_caida/`; they are only needed to rebuild the instances.

---

# New Version of the Model (`_new` files)

| File | Contents |
|---|---|
| `src/cdn_model_new.py` | Corrected model: response time of each demand point, demand-weighted objective, the same cost of the capacity in DSR and ISR, empty servers, strengthening strategies, heuristic, and enumeration |
| `experiments/cdn_experiments_new.py` | Stages of the experiments: `test`, `single`, `compare` (plain against strengthened), `ablation`, `small`, `hetero`, `large`, `medium` |
| `tests/validate_new.py` | Checks all the configurations of the model against enumeration |
| `analysis/cdn_tables_new.py` | Tables, from the finished runs in `results/new/` |
| `run_experiments_new.sh` | Runs everything |

**Units.** `caida_instance` converts latitude and longitude into Earth-centered coordinates in km, so that distances are Euclidean in R^3; times are in ms, with `KAPPA1 = 0.01` ms/km, and the request rates are scaled to the load level `TAU = 0.1` ms (mean service time of a cache hit if all the demand were served by one edge server with the minimum budget). One point of the data with latitude 93 is excluded.

To run the experiments (MOSEK license in `~/mosek/mosek.lic`):

```bash
./run_experiments_new.sh
```

The script can be stopped and started again, and the finished runs are not repeated. `python3 experiments/cdn_experiments_new.py --list` shows the number of runs of each stage.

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
