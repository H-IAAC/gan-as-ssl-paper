# 3. Running the experiments

Contents: [how the runner works](#1-how-the-runner-works) ·
[the experiments CSV](#2-reading-an-experiments-csv) ·
[the experiments of the paper](#3-the-experiments-of-the-paper) ·
[running them](#4-running) · [aggregating the results](#5-aggregating-the-results) ·
[troubleshooting](#6-troubleshooting)

## 1. How the runner works

```
experiments/<stage>/experiments_*.csv  ─┐
experiments/<stage>/overrides/*.csv     ├─ execution_planner.py ─► generated_executions_<run>.csv ─ submit_it.py (Ray) ─► logs/<run>/<uid>/final/
base_configs/**.yaml                   ─┘   (one row per command)                                                    checkpoints/, metrics_*.yaml
```

1. **Plan** (`benchmarks/execution_planner.py`). A few lines of CSV expand into
   hundreds of concrete executions. Each row of the generated plan has an `execution/uid`
   (hash of model + data + pipeline + overrides), the `execution/bash_command` to run, its
   dependency (`backbone/load_from_uid`) and an `execution/status`
   (`unknown → running → completed | failed`). The same configs always give the same UIDs.
2. **Run** (`benchmarks/submit_it.py`). It sends the rows to a local Ray cluster
   in dependency order (all pre-trainings, then fine-tunings, then evaluations) and writes the
   status back into the plan CSV. Rows already `completed` are skipped and `failed` rows are
   retried, so **a run can be interrupted and resumed by running the same command again**.
3. **Aggregate** (`scripts/build_results.py`). It reads the `metrics_*.yaml` of every
   `evaluate_*` row and builds `Results.html`.

`scripts/run_experiment.sh` does steps 1 and 2 for one CSV and one repetition. It is the
cleaned-up version of the `experiment_setup.sh` files used during the paper.
`scripts/run_all.sh` calls it for every CSV × 5 repetitions, then does step 3.

## 2. Reading an experiments CSV

One row = one **step** of a protocol. With wildcards, it becomes many executions:

```csv
execution/id,model/config,model/name,model/override_id,data/data_module,data/view,data/dataset,data/partition,data/name,data/override_id,pipeline/task,pipeline/name,pipeline/override_id,backbone/load_from_id,ckpt/resume
pretrain_gan_tcgan_0,train,gan_tcgan,,rodrigues_2024,daghar_standardized_balanced_copy,*,train,*,,har,train_without_early_stopping,train_300_no,,
finetune_gan_tcgan_0,finetune,gan_tcgan,,multimodal_df,daghar_standardized_balanced_copy,*,train,,*,har,train,,"other.""execution/id"" = ""pretrain_gan_tcgan_0"" AND this.""data/dataset"" = other.""data/dataset""",
evaluate_gan_tcgan_ssl_0,finetune,gan_tcgan,,multimodal_df,...,*,test,,multimodal_perc_100,har,evaluate,,"other.""execution/id"" = ""finetune_gan_tcgan_0"" AND this.""data/dataset"" = other.""data/dataset"" AND this.""data/name"" = other.""data/name"" AND other.""model/override_id"" = this.""model/override_id""",true
super_gan_tcgan_0,supervised,gan_tcgan,,multimodal_df,...,*,train,,*,har,train,,,
evaluate_gan_tcgan_super_0,supervised,gan_tcgan,,multimodal_df,...,*,test,,multimodal_perc_100,har,evaluate,,"other.""execution/id"" = ""super_gan_tcgan_0"" AND ...",true
```

| Column | Points to | In this paper |
|---|---|---|
| `execution/id` | free name, **parsed later**: `<step>_<method>_<encoder>[_<ssl\|super>]_<n>` | `pretrain_`, `finetune_`, `super_`, `evaluate_` |
| `model/config` + `model/name` | `base_configs/models/<config>/<name>.yaml` | `train` = SSL pre-training, `finetune` = load the pre-trained encoder + head, `supervised` = same network from scratch |
| `model/override_id` | row of `overrides/models.csv`; **empty = all of them** | `full_finetune` (`freeze_backbone=False`) and `freeze` (`freeze_backbone=True`), so every fine-tuning exists in both versions |
| `data/data_module`, `data/view`, `data/dataset`, `data/partition`, `data/name` | `base_configs/data_modules/<module>/<view>/<dataset>/<partition>/<name>.yaml` | `rodrigues_2024` (per-user CSVs) for pre-training; `multimodal_df` (standardized view) for fine-tuning/test. `*` = all 6 datasets |
| `data/override_id` | row of `overrides/data_modules.csv`; `*` = all | `multimodal_samples_001` … `_200` (N samples per class) and `multimodal_perc_100` (all data) |
| `pipeline/task` + `pipeline/name` | `base_configs/pipelines/<task>/<name>.yaml` | `train_without_early_stopping` (pre-training), `train` (fine-tuning/supervised), `evaluate` |
| `pipeline/override_id` | row of `overrides/pipelines.csv` | `train_100_no` / `train_300_no` / `train_600_no` = max_epochs of pre-training |
| `backbone/load_from_id` | SQL condition choosing the **parent** run (`other`) of this one (`this`) | pre-train → fine-tune on the **same dataset**; fine-tune → evaluate with the same dataset, data size and freeze/full |
| `ckpt/resume` | `true`: load the parent's checkpoint as the model to evaluate | evaluation loads the fine-tuned `best.ckpt` |

### How many executions one block makes

For one model and one repetition:

| Step | Count | Why |
|---|---:|---|
| `pretrain` | 6 | 1 per dataset (each dataset is pre-trained on itself) |
| `finetune` | 96 | 6 datasets × 8 data sizes × 2 (`full_finetune`, `freeze`) |
| `evaluate_*_ssl` | 96 | 1 per fine-tuning |
| `super` | 48 | 6 datasets × 8 data sizes |
| `evaluate_*_super` | 48 | 1 per supervised run |
| **Total** | **294** | 198 if there is no supervised baseline |

### Training settings (from the YAML files)

| | Pre-training | Fine-tuning / supervised | Evaluation |
|---|---|---|---|
| Pipeline | `train_without_early_stopping.yaml` | `train.yaml` | `evaluate.yaml` |
| Epochs | TFC: 100 · TCGAN/TTSGAN: **300** · LFR: **600** | 100, early stopping on `val_loss` (patience 50) | – |
| Checkpoint used next | last epoch (`best.ckpt`, saved without a monitored metric) | `best.ckpt` = lowest `val_loss` | – |
| Data | `CPC_daghar_data/<ds>` train+val, window 60, batch 64 | `standardized_view/<ds>/train.csv`, N samples/class (seed 46), batch 64 | `standardized_view/<ds>/test.csv` |
| Learning rate | TCGAN: G 2e-4 / D 2e-4 · TTSGAN: G 1e-4 / D 3e-4 · LFR: 3e-4 · TFC: 3e-4 (Adam, betas 0.9/0.99, weight decay 3e-4) | 1e-3 (Adam, constant, no scheduler) | – |
| Metrics | – | – | accuracy, balanced accuracy, F1 macro/micro, precision, recall |

Optimizer, learning rate and architecture details are in each `base_configs/models/**.yaml`.

**Repetitions.** Each repetition is a separate plan with its own `log_dir`. All of them use
`--seed 46`, including the sampling of the N examples per class. The differences between
repetitions come from non-deterministic GPU kernels (`benchmark: True`,
`deterministic: warn` in the pipelines). Expect a fresh reproduction to match the paper
within the error bars, not to the last digit.

## 3. The experiments of the paper

Three stages, each a folder in [`experiments/`](../experiments). Each stage runs 5
repetitions. The stages do not depend on each other and can run in any order.

### Stage 1 — LFR baselines · [`experiments/stage1_lfr`](../experiments/stage1_lfr)

| CSV | Models | Plan size | Pre-training epochs |
|---|---|---:|---:|
| `experiments.csv` | `lfr_default`, `lfr_cnnpff`, `lfr_tcgan`, `lfr_ttsgan` | 1176 | 600 |

The supervised baselines of `lfr_tcgan` / `lfr_ttsgan` reuse the `gan_tcgan` / `gan_ttsgan`
supervised configs (same encoder); they are not drawn in `Results.html`.
Original location: `Minerva-Exps/benchmarks/experiments/har_lfr_comparisson_gans`,
runs `run_test_all_lfr_once_per_dataset_{0..4}`.

### Stage 2 — GANs and TFC · [`experiments/stage2_tfc_and_gans`](../experiments/stage2_tfc_and_gans)

| CSV | Models | Plan size | Pre-training epochs |
|---|---|---:|---:|
| `experiments.csv` | `gan_tcgan`, `gan_ttsgan` (300), `tfc_cnnpf` → `tfc_cnnpff` in the figure, `tfc_tfc` (100) | 1176 | 300 / 100 |

The **main comparison of the paper**: the GAN discriminators used as SSL encoders against TFC.
Original: `har_tfc_and_gan_comparisson_lfr`, runs `run_test_all_tfc_and_gan_once_per_dataset_{0..4}`.

### Stage 3 — TFC with GAN encoders · [`experiments/stage3_tfc_with_gan_encoders`](../experiments/stage3_tfc_with_gan_encoders)

Same overrides for the 4 CSVs. Pre-training: TFC, 100 epochs.

| CSV | Models in the figure | Plan size | What it tests |
|---|---|---:|---|
| `experiments_tfc_tcgan.csv` | `tfc_tcgan` | 294 | TFC whose time/frequency encoders are TCGAN discriminators (complete encoder at fine-tuning) |
| `experiments_tfc_ttsgan.csv` | `tfc_ttsgan` | 294 | same with TTSGAN discriminators |
| `experiments_gan_time_encoders.csv` | `tfc_tcganTimeEncoder`, `tfc_ttsganTimeEncoder` | 396 | fine-tune only the **time** encoder of the two models above |
| `experiments_tfc_cnnpf_time_encoders.csv` | `tfc_cnnpfTimeEncoder`, `tfc_tfcTimeEncoder` | 396 | fine-tune only the time encoder of TFC-CNNPFF and default TFC (the "TFC" column of the README table) |

Original: `har_tfc_tcgan_comparisson`, CSVs `experiments tcgan.csv`, `experiments ttsgan.csv`,
`experiments tfc time encoders.csv`, `experiments.csv`; runs
`run_test_all_tfc_and_{tcgan,ttsgan,ttsgan_and_tcgan_time_encoder,tfc_and_cnnpf_time_encoder}_once_per_dataset_*`
(for the last one, repetitions 0, 1, 2, 4, 5 were used).

### Time and disk

Measured on the original runs (one GTX 1080, `NUM_CPUS=4`, `WORKERS=6`), per repetition:

| Plan | Time per repetition | Logs per stage (5 rep.) |
|---|---:|---:|
| Stage 1 (LFR, 600 epochs) | not measured, longest pre-training | – |
| Stage 2 | ≈ 9.4 h | ≈ 27 GB |
| Stage 3, each `tfc_tcgan` / `tfc_ttsgan` | ≈ 2.7 h | ≈ 37 GB (all 4 CSVs) |
| Stage 3, each `*_time_encoders` | ≈ 3.5 h | |

Stages 2 and 3 alone take about 5 × 22 h ≈ 4.5 days on one GPU. These are estimates from file
timestamps.

## 4. Running

All commands from `gan-as-ssl-paper/`. Results go to `RUNS_DIR` (default `WORKSPACE/paper_runs`).

```bash
# everything: 3 stages × all CSVs × 5 repetitions, then builds paper_runs/results/Results.html
bash scripts/run_all.sh

# only plan (no training) — checks the setup
bash scripts/run_all.sh --dry-run

# one stage / fewer repetitions
ONLY=stage2_tfc_and_gans bash scripts/run_all.sh
REPS="0" bash scripts/run_all.sh

# one CSV, one repetition (what the original experiment_setup.sh did)
bash scripts/run_experiment.sh stage3_tfc_with_gan_encoders experiments_tfc_tcgan.csv run_tfc_tcgan_0
```

Runs take days: start them inside `tmux` or `screen` (or with `nohup ... &`) so they survive
a disconnect.

### Resources

| Variable | Default | Meaning |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `0` | GPUs to use, e.g. `0,1` |
| `NUM_GPUS` | number of ids above | GPUs given to Ray |
| `NUM_CPUS` | `4` | CPUs given to Ray. Each execution takes 1, so this caps parallel runs |
| `WORKERS` | `6` | each execution reserves `1/WORKERS` of a GPU |

Parallel executions = `min(NUM_CPUS, WORKERS × NUM_GPUS)`. Lower `WORKERS` if you get CUDA
out-of-memory. Example for 2 GPUs: `CUDA_VISIBLE_DEVICES=0,1 NUM_CPUS=8 WORKERS=4 bash scripts/run_all.sh`.

### Following progress

* The script prints `[status] {'completed': …, 'unknown': …}` before and after each plan.
* Ray dashboard: <http://localhost:8265> (forward the port when working over SSH/VS Code).
* The plan CSV is updated live:
  `python benchmarks/check_run_status.py $RUNS_DIR/<stage>/configs/generated_executions_<run>.csv`.
* Output of one execution: `$RUNS_DIR/<stage>/logs/<run>/<uid>/final/log.txt`
  (`metrics.csv` has the training curves).

### Resuming and re-running

* **Stopped with Ctrl+C or a crash?** Run the same command again. If the machine died hard,
  some rows may still say `running` and would never be retried; add `--reset-running`:
  `bash scripts/run_all.sh --reset-running`.
* **One execution failed?** Read its `log.txt`. To debug it alone, copy its
  `execution/bash_command` from the plan CSV and run it from `gan-as-ssl-paper/benchmarks`.
* **Start a repetition from scratch?** Delete its plan CSV and its `logs/<run>` folder.
* **Never run two `submit_it.py` at the same time on one machine**: both use
  `/tmp/experiments.sqlite`. `run_experiment.sh` refuses to start if another one is running.

## 5. Aggregating the results

`run_all.sh` does it at the end. By hand:

```bash
python scripts/build_results.py \
  --plans "$RUNS_DIR"/*/configs/generated_executions_*.csv \
  --out-dir "$RUNS_DIR/results"                  # add --metric balanced_accuracy, f1_score_macro, ...
```

Output: `results_raw.json`, `merged.json`, `results_summary.csv`, `Results.html`
(read them as in [01_reading_results.md](01_reading_results.md)).

* Reproduced only part of it? Add the paper's numbers for the rest:
  `--extra-json results/merged.json`. Lists are **concatenated**, so do not merge a model with
  itself: you would get 10 repetitions instead of 5.
* `build_results.py` does what the `experiment_visualizer.ipynb` notebooks in Minerva-Exps did.
  Run on the original logs, it reproduces `results/merged.json` and the published
  `Results.html` (same 216 curves and values).

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Plan has 0 rows or the planner fails on a path | `base_configs` or `overrides` path is wrong. Use the scripts, they set them. |
| `[warn] N evaluate runs have no metrics file yet` | Those runs did not finish. Check the status of the plan and resume. |
| Everything is `failed` instantly | Read one `log.txt`. Usually missing data (`CPC_daghar_data`) or the wrong working directory. |
| CUDA out of memory | Lower `WORKERS` (fewer runs per GPU). TTSGAN is the heaviest. |
| `ConnectionError` from Ray | `ray stop --force` and start again. Check that port 6379 is free. |
| Rows stay `running` forever | `--reset-running` (see above). |

### Adding a new experiment

Copy a stage folder, edit its `experiments.csv` (new model → add its YAML to
`base_configs/models/{train,finetune,supervised}/`), run `run_experiment.sh <new_stage> ...`.
Keep the `execution/id` pattern `<step>_<method>_<encoder>[_<ssl|super>]_<n>`, because
`build_results.py` parses it, and use `_` only between those fields (write `tcganTimeEncoder`,
not `tcgan_time_encoder`).
