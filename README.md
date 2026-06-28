# Machine-Learning–Based Dynamic Resource Allocation in Network Function Virtualization

Predict how much CPU a **Virtual Network Function (VNF)** needs from its current traffic load, using machine-learning regression — and feed those predictions into a VNF placement algorithm so that each instance gets *just enough* resources instead of a static, hand-picked amount.

Virtual network functions (e.g., firewalls, load balancers, proxies, or video optimizers) run on commodity x86 servers and can be instantiated, terminated, or migrated on demand. The resources a VNF instance needs depend on the load it processes and on the VNF's own performance characteristics, so a fixed allocation is almost always either wasteful (over-allocation) or unsafe (under-allocation). This project learns the load→resource relationship from raw VNF benchmark measurements and uses the resulting models to allocate resources dynamically.

This repository accompanies the paper:

> **"Machine Learning for Dynamic Resource Allocation in Network Function Virtualization"**
> Stefan Schneider, Narayanan Puthenpurayil Satheeschandran, Manuel Peuster, and Holger Karl.
> IEEE Conference on Network Softwarization (NetSoft), 2020.

It contains real-world VNF performance data, code to train ML models on that data, ready-to-use trained models, and all of the data used to evaluate the impact of ML on VNF placement. As a concrete example, a joint scaling-and-placement algorithm (B-JointSP) was adjusted to consume these models.

---

## Table of contents

- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [The data](#the-data)
- [The models](#the-models)
- [Setup](#setup)
- [Usage](#usage)
- [Notebook reference](#notebook-reference)
- [Reproducing the figures](#reproducing-the-figures)
- [Maintenance notes (bug fixes & known issues)](#maintenance-notes)
- [Ideas for future work](#ideas-for-future-work)
- [Citation](#citation)

---

## How it works

The core idea is a one-dimensional regression problem:

```
input  x = traffic load reaching a VNF instance   (max. throughput, kB/s)
output y = CPU share the VNF needs to sustain it  (cpu_bw, 0.0–1.0)
```

1. **Benchmark.** Each VNF (Nginx load balancer, HAProxy, Squid proxy) was stress-tested at many CPU settings, recording the throughput it could sustain. These raw measurements live in `vnf_data/`.
2. **Train.** Several regression models are fit to the (load, CPU) pairs, with optional hyperparameter tuning via grid-search cross-validation. Trained models and the input scaler are serialized to `ml_models/`.
3. **Predict & place.** During placement, the model answers "for *this* incoming load, how much CPU should this instance get?" The externally-run B-JointSP algorithm calls the model for each instance instead of using a fixed value. Its output placements (CPU allocated, number of instances, delays, runtime) are saved as YAML in `placement_data/`.
4. **Evaluate.** The placement YAMLs are parsed back in and plotted to compare ML-driven allocation against the `fixed` baseline and a `true` (ground-truth) reference.

A `FixedModel` (always predicts a constant, e.g. `0.8`) is implemented as a scikit-learn estimator so the static baseline can be cross-validated and compared on equal footing with the learned models.

## Architecture

![Architecture of the ML-based VNF resource allocation pipeline](architecture.png)

Data flows top to bottom: raw VNF benchmarks (and a synthetic generator) are preprocessed, scaled, and used to train and tune seven regressors. The trained models and the fitted scaler are saved to `ml_models/`, where an external B-JointSP placement step consumes them — querying each model with the current load to decide CPU. Its YAML results are parsed by the evaluation notebooks into comparison plots.

The repository is **entirely notebook-driven** — there is no importable Python package or CLI. Shared logic (the `FixedModel` class, `select_and_rename`, `cross_validation_rmse`, `read_results`, plotting helpers) is *duplicated across notebooks* rather than factored into a module. See [Ideas for future work](#ideas-for-future-work).

## Repository layout

```
.
├── example.ipynb            # Motivational example: over/under-allocation illustration
├── synth_data.ipynb         # Synthetic log-curve data; train + tune all models
├── vnf_web.ipynb            # Real web VNF data; full train/tune/compare pipeline
├── placement_eval.ipynb     # Parse B-JointSP placement YAMLs; CPU/instances/delay plots
├── runtime.ipynb            # Prediction- vs placement-time benchmarking
│
├── vnf_data/                # Raw VNF benchmark CSVs
│   ├── csv_experiments_WEB1.csv   # Nginx load balancer
│   ├── csv_experiments_WEB2.csv   # HAProxy load balancer
│   ├── csv_experiments_WEB3.csv   # Squid proxy
│   └── csv_experiments_IoT1.csv   # IoT workload (not used by current notebooks)
│
├── ml_models/               # Trained models + scaler, per VNF
│   ├── nginx/   squid/   synth_data/    # *.joblib (one file per algorithm)
│
├── placement_data/          # B-JointSP placement results (YAML), grouped by
│   ├── synth_data/          #   dataset → scenario → model (fixed/linear/svr/ml/...)
│   └── web_data/
│
├── plots/                   # Generated figures (PDF and PNG)
├── requirements.txt         # Loose dependency list
└── requirements_freeze.txt  # Exact pinned versions known to work
```

## The data

Each row in `vnf_data/csv_experiments_WEB*.csv` is one benchmark run with many columns; the notebooks keep only three and rename them:

| Original column                                              | Renamed to              | Meaning                          |
|-------------------------------------------------------------|-------------------------|----------------------------------|
| `param__func__mp.input__cmd_start`                          | `size`                  | small (HTML) vs big (video) flow |
| `metric__mp.input.vdu01.0__ab_transfer_rate_kbyte_per_second` | `Max. throughput [kB/s]` | sustained load (feature `x`)     |
| `param__func__de.upb.<vnf>__cpu_bw`                         | `CPU`                   | allocated CPU share (target `y`) |

Filtering keeps memory `= 128` and a chosen flow size, then appends 20 synthetic `(0, 0)` points so models learn that zero load needs zero CPU. The three web VNFs map as: **WEB1 → Nginx**, **WEB2 → HAProxy**, **WEB3 → Squid**.

`synth_data.ipynb` / `example.ipynb` instead generate data from a closed-form curve `throughput = log2(1 + 100·cpu)`, useful for clean illustrations.

## The models

Seven estimators are trained and compared for each VNF (scikit-learn unless noted):

| Label    | Estimator                    | Tuned hyperparameters                         |
|----------|------------------------------|-----------------------------------------------|
| Linear   | `LinearRegression`           | —                                             |
| Ridge    | `Ridge`                      | `alpha`                                        |
| SVR      | `SVR`                        | `kernel`, `C`, `epsilon`                       |
| Forest   | `RandomForestRegressor`      | `n_estimators`                                 |
| Boosting | `GradientBoostingRegressor`  | `learning_rate`, `n_estimators`                |
| MLP      | `MLPRegressor`               | `hidden_layer_sizes`, `alpha`, `learning_rate_init` |
| Fixed    | `FixedModel` (custom)        | — (constant baseline, e.g. 0.8)                |

Models are evaluated with k-fold cross-validation (RMSE), optionally tuned with `GridSearchCV`, then refit on the full data and saved as `ml_models/<vnf>/<EstimatorName>.joblib` alongside the fitted `scaler.joblib`. Inputs are min-max scaled before training; **you must apply the same saved scaler before predicting.**

## Setup

Requires **Python 3.6+** (the pinned stack in `requirements_freeze.txt` was validated on Python 3.6–3.8).

```bash
python -m venv venv && source venv/bin/activate   # recommended
pip install -r requirements.txt
```

If installation fails (especially around `scikit-learn==0.21.3` / `numpy`), use the exact pins:

```bash
pip install -r requirements_freeze.txt
```

> **Heads-up on modern environments.** `requirements.txt` pins `scikit-learn==0.21.3` (2019) and `numpy==1.22.0`, which do **not** build on recent Python (3.11+). For a current setup, either use Python 3.8 with the pinned versions, or upgrade to recent scikit-learn/NumPy/pandas — the notebooks have been updated to run on **pandas ≥ 2.0** and **seaborn ≥ 0.12** (see [Maintenance notes](#maintenance-notes)). Re-training models on a different scikit-learn version may produce `.joblib` files that warn when loaded by other versions.

## Usage

All code runs in Jupyter notebooks:

```bash
jupyter lab
```

A typical end-to-end run for the real web data:

1. Open **`vnf_web.ipynb`** and run all cells. This loads the CSVs, builds the Nginx and Squid datasets, trains/tunes all seven models, writes them to `ml_models/`, and saves comparison plots to `plots/`.
2. (External step) Run the adjusted B-JointSP algorithm with these models to produce placement YAMLs. Pre-computed results already ship in `placement_data/`.
3. Open **`placement_eval.ipynb`** to plot CPU usage, instance counts, and delays per model.
4. Open **`runtime.ipynb`** to compare prediction vs placement runtimes.

To use a trained model directly in your own code:

```python
import joblib, pandas as pd

scaler = joblib.load("ml_models/nginx/scaler.joblib")
model  = joblib.load("ml_models/nginx/SVR.joblib")

load = pd.DataFrame({"Max. throughput [kB/s]": [1500]})
cpu  = model.predict(scaler.transform(load))   # remember to scale first
print(cpu)   # predicted CPU share for that load
```

## Notebook reference

| Notebook              | Purpose                                                                                         |
|-----------------------|-------------------------------------------------------------------------------------------------|
| `example.ipynb`       | Motivational figure illustrating over- and under-allocation vs a fixed baseline.                |
| `synth_data.ipynb`    | Generate synthetic log-curve data; train, tune, and compare all models (default vs scaled vs tuned). |
| `vnf_web.ipynb`       | Full pipeline on real web VNF data: load, clean, train, grid-search tune, compare RMSE, save models. |
| `placement_eval.ipynb`| Parse B-JointSP placement YAMLs and plot total CPU, number of instances, and end-to-end delay.   |
| `runtime.ipynb`       | Benchmark per-model prediction time and full placement time; produce combined runtime figures.   |

## Reproducing the figures

Figures are written to `plots/` as PDF and PNG. Running the notebooks regenerates, among others: `web_vnf_data.pdf`, `nginx_default-tuned_rmse.pdf`, `squid_model_comparison.pdf`, `web_data_total_cpu.pdf`, `prediction_times.pdf`, and `runtimes.pdf`. Note that `runtime.ipynb` hard-codes a reference set of prediction times (because random-forest prediction latency changed across scikit-learn versions); re-measuring on your machine will overwrite those values.

## Maintenance notes

The notebooks were written against a 2019/2020 scientific-Python stack. The following **real bugs and compatibility breakages have been fixed in this copy** so the notebooks run on a modern stack:

| File | Issue | Fix |
|------|-------|-----|
| `vnf_web.ipynb`, `runtime.ipynb` | `DataFrame.append(...)` — **removed in pandas 2.0**, hard failure | rewritten as `pd.concat([...], ignore_index=True)` |
| `vnf_web.ipynb` | `predict_plot_all` recorded prediction time as `start - time.time()` → **always negative** | corrected to `time.time() - start` |
| `vnf_web.ipynb`, `synth_data.ipynb` | `hidden_layer_sizes` list contained `(256)` — a plain `int`, not a tuple → malformed MLP grid | corrected to `(256,)` |
| `example.ipynb` | `from google.colab import drive` / `drive.mount(...)` — **Colab-only**, crashes local Jupyter | commented out with a note |
| `example.ipynb` | `sns.lineplot(x, y)` positional args — **removed in seaborn 0.12** | switched to keyword `x=`/`y=` |
| `vnf_web.ipynb`, `runtime.ipynb` | `select_and_rename` renamed a DataFrame slice in place → `SettingWithCopyWarning`/chained-assignment | rewritten as `df[cols].copy().rename(columns=mapping)` |

Remaining **known issues / sharp edges** (not changed, to preserve original behavior — review before relying on them):

- **Train/predict scaling mismatch.** In `synth_data.ipynb`, `plot_predictions` refits and predicts on *unscaled* `X`, while the saved models were tuned on *scaled* input. The plot is internally consistent but does not reflect how the persisted models expect to be called.
- **`runtime.ipynb` `prepare_data`** calls `scaler.fit_transform(X)` but discards the result and returns unscaled `X` (the scaler is later reloaded from disk). Harmless but misleading.
- **Pinned ancient dependencies.** `requirements.txt` (`scikit-learn==0.21.3`, `numpy==1.22.0`) won't install on Python 3.11+. Loading the shipped `.joblib` models under a newer scikit-learn will emit version-mismatch warnings and is not guaranteed reproducible — re-train if in doubt.
- **Unused data.** `vnf_data/csv_experiments_IoT1.csv` and `placement_data/web_data/runtime_old/` are present but not referenced by any notebook.
- **Duplicated code.** `FixedModel`, `select_and_rename`, `cross_validation_rmse`, and `read_results` are copy-pasted across notebooks; fixing a bug means editing several files.

## Ideas for future work

A few directions to extend the project beyond the published experiments:

- **Refactor shared logic into a small package** (`vnfalloc/`) — one definition of `FixedModel`, data loading, CV, and plotting — so notebooks just orchestrate. Removes the duplication noted above and makes the code unit-testable.
- **Multi-feature models.** Current models use a single feature (throughput). Memory, flow size (small/big), concurrency level, and VNF type are all available in the raw CSVs — a multivariate model (or one model per VNF type with shared features) could be markedly more accurate and generalize across VNFs.
- **Predict memory too, not just CPU.** The data already contains a `Memory` column that is currently fixed at 128; jointly predicting CPU *and* memory would make placement decisions richer.
- **Quantify the allocation trade-off directly.** Add an asymmetric loss (under-allocation, which breaks SLAs, is worse than over-allocation) instead of plain RMSE, so model selection optimizes the metric that actually matters operationally.
- **Online / incremental learning.** Real traffic drifts. A model that updates from live telemetry (or periodically retrains) would track changing VNF behavior; pair it with confidence-aware allocation (predict an interval, allocate at an upper quantile for safety).
- **Modern, reproducible environment.** Provide a working `environment.yml`/updated pins for current scikit-learn, plus a smoke-test notebook or `pytest` that trains on a tiny slice and asserts the pipeline runs — guards against the kind of API breakage fixed above.
- **Package the predictor as a service.** A tiny REST/gRPC endpoint (`load → predicted CPU`) would let any orchestrator, not just the patched B-JointSP, consume the models.
- **Broaden the VNF/topology coverage.** Only Abilene-based scenarios and three web VNFs are evaluated; adding the IoT workload (already in the repo) and more network topologies would strengthen the generality claims.

## Citation

If you use this work, please cite the paper:

> "Machine Learning for Dynamic Resource Allocation in Network Function Virtualization" by Stefan Schneider, Narayanan Puthenpurayil Satheeschandran, Manuel Peuster, and Holger Karl. IEEE Conference on Network Softwarization (NetSoft), 2020.

```bibtex
@inproceedings{schneider2020ml,
  title     = {Machine Learning for Dynamic Resource Allocation in Network Function Virtualization},
  author    = {Schneider, Stefan and Satheeschandran, Narayanan Puthenpurayil and Peuster, Manuel and Karl, Holger},
  booktitle = {IEEE Conference on Network Softwarization (NetSoft)},
  year      = {2020}
}
```
