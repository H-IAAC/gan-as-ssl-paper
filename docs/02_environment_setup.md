# 2. Setting up the environment from zero

Goal: a machine where `bash scripts/run_all.sh` reproduces the paper. Steps 1 to 4 take
about 15 minutes, plus the data download.

## What you need

| | |
|---|---|
| GPU | 1 NVIDIA GPU with CUDA. The paper was run on a single 8 GB GTX 1080. More GPUs make it faster. |
| Software | Linux, NVIDIA driver, `git`, `curl`, `unzip`, and either **Docker + NVIDIA Container Toolkit** (recommended) or **Python 3.10**. |
| Disk | ≈ 1 GB of data, plus **≈ 100 GB for logs and checkpoints** if you run everything. |
| Time | See [03_running_experiments.md](03_running_experiments.md#time-and-disk). Count on several days of GPU time for the full reproduction. |

## The pieces

```
WORKSPACE/
├── gan-as-ssl-paper/     this folder: frozen configs, scripts, docs, results, benchmarks/ (experiment runner)
├── Minerva/              "minerva" library: models (TFC, LFR), data modules, training pipeline
├── standardized_view/    DAGHAR standardized view: fine-tuning and test data
└── CPC_daghar_data/      DAGHAR as one CSV per user: pre-training data
```

* **Minerva** ([`discovery-unicamp/Minerva`](https://github.com/discovery-unicamp/Minerva), public,
  commit `d2fd0d8` = tag `v0.3.11-beta`) is a PyTorch Lightning framework. The paper runs used
  the development fork (Minerva-Dev, branch `205-feature-request-add-tcgan-and-timegan`), which
  is not public; the GAN and LFR code used in the paper is frozen in `models/`, and with the
  public Minerva the full plan (dry run) and a GPU smoke test run without changes.
  Every run is `python -m minerva.pipelines.lightning_pipeline --config ... --model ... --data ...`
  with YAML files.
* **`benchmarks/`** (`execution_planner.py`, `submit_it.py`, `check_run_status.py`) turns a
  short CSV describing the experiments into hundreds of those commands and runs them on a Ray
  cluster. It is an unmodified copy of the runner in
  [`discovery-unicamp/Minerva-Exps`](https://github.com/discovery-unicamp/Minerva-Exps) (MIT;
  source commit in [`benchmarks/README.md`](../benchmarks/README.md)), so Minerva-Exps does not
  need to be cloned. Its own
  [`benchmarks/README.md`](https://github.com/discovery-unicamp/Minerva-Exps/blob/main/benchmarks/README.md)
  explains the framework in detail.
* `gan-as-ssl-paper/base_configs/` holds a **frozen copy** of the YAML files used in the paper
  (models, data modules, pipelines), so the runs do not depend on later changes in Minerva-Exps.

> The data paths in `base_configs/data_modules/**.yaml` are relative
> (`../../standardized_view/KuHar/`, `../../CPC_daghar_data/kuhar`) and are resolved from
> `WORKSPACE/gan-as-ssl-paper/benchmarks`. Keep the layout above and the scripts handle the rest.

## Step 1. Get a container (recommended)

The paper used the NVIDIA PyTorch image `nvcr.io/nvidia/pytorch:23.06-py3`:

```bash
mkdir -p ~/gan-ssl && cd ~/gan-ssl          # this will be WORKSPACE
git clone <repository that contains gan-as-ssl-paper>   # puts gan-as-ssl-paper/ here
docker run --gpus all -it --name gan-ssl \
  --shm-size 8g --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 8265:8265 -v "$PWD":/workspace -w /workspace \
  nvcr.io/nvidia/pytorch:23.06-py3 bash
```

Inside the container, `/workspace` is your WORKSPACE. `-p 8265:8265` exposes the Ray dashboard.
`--shm-size`/`--ipc host` avoid DataLoader crashes. If you use VS Code Dev Containers,
the same image and `runArgs` work.

**Without Docker**: create a Python 3.10 environment (`conda create -n gan-ssl python=3.10`)
with a CUDA-enabled PyTorch, then continue. Everything else is the same.

## Step 2. Run the setup script

```bash
cd /workspace/gan-as-ssl-paper
bash scripts/setup_environment.sh
```

It:
1. clones the public **Minerva** next to this folder, at commit `d2fd0d8` (tag `v0.3.11-beta`;
   override with `MINERVA_REF`);
2. `pip install -e Minerva`, `pip install -e models` (see below) and installs [`requirements-paper.txt`](../requirements-paper.txt)
   (the exact versions used: torch 2.6.0, lightning 2.5.1, ray 2.51.1, numpy 1.23.5, ...);
3. downloads the DAGHAR standardized view from Zenodo
   ([record 13987073](https://zenodo.org/records/13987073)) into `standardized_view/`;
4. builds `CPC_daghar_data/` from the standardized view (see below);
5. prints the installed versions, whether CUDA works, and whether each dataset folder is there.

You can run it again at any time. It skips what is already in place.

### Model code (`models/`)

The TCGAN, TTSGAN and LFR classes used in the paper are frozen in [`models/gan_ssl_models`](../models/gan_ssl_models)
(`gans.py`, `lfr.py`), and the configs point to them (`class_path: gan_ssl_models.gans.TCGAN_Encoder`,
`gan_ssl_models.lfr.LearnFromRandomnessModel`, ...). So the GAN code does not need to exist in the
installed Minerva, and the LFR fix used in the paper is always applied. Everything else (TFC,
CNN_PF, LFR HAR architectures, data modules, pipeline) comes from `minerva`.

## Step 3. Pre-training data (`CPC_daghar_data`)

Pre-training runs (`pretrain_*` rows) use `minerva.data.data_modules.har_rodrigues_24.HARDataModuleCPC`,
which reads DAGHAR in the layout of Rodrigues et al. (2024): one CSV per user, split into
folders:

```
CPC_daghar_data/
├── kuhar/      {train,val,test}/<user>.csv
├── motion/     (MotionSense)
├── rw-tight/   (RealWorld thigh — the folder name is spelled "tight")
├── rw-waist/
├── uci/
└── wisdm/
```

Columns of each CSV:
`accel-x, accel-y, accel-z, gyro-x, gyro-y, gyro-z, user, standard activity code, activity code`.

This folder is **not a separate download**: it is the standardized view with each 60-sample
window unrolled into 60 rows and the windows of each user written, in order, to that user's
CSV. The pre-training data module cuts the series back into the same windows
(`window: 60`, `overlap: 60`, i.e. no overlap). `activity code` repeats `standard activity
code`; only `standard activity code` is read. The setup script builds it with:

```bash
python scripts/make_cpc_daghar_data.py --src ../standardized_view --dst ../CPC_daghar_data
```

The output was checked against the folder used in the paper with `--check`: identical in all
6 datasets and splits (same files, values, users and labels).

## Step 4. Check

> **Secrets in logs.** The public Minerva saves every environment variable in each run's
> `run_*.yaml`. `scripts/run_experiment.sh` (and so `run_all.sh`) removes tokens, keys and
> e-mails from the environment first ([`scripts/safe_env.sh`](../scripts/safe_env.sh)). If you
> run `minerva` by hand, do it inside `(source scripts/safe_env.sh && ...)`, as below.

```bash
bash scripts/run_all.sh --dry-run
```

This only *plans* the runs (no training): for each experiment it should print
`[status] {'unknown': N}` with N = 1176 (stages 1 and 2), 294 or 396 (stage 3). If that works,
the code, the configs and the paths are all in place.

Optional 1-minute GPU test (one epoch of one pre-training):

```bash
(source scripts/safe_env.sh && cd benchmarks &&
python -m minerva.pipelines.lightning_pipeline --seed 46 \
  --config ../../gan-as-ssl-paper/base_configs/pipelines/har/train_without_early_stopping.yaml \
  --trainer.max_epochs=1 --trainer.logger.save_dir /tmp/smoke \
  --model ../../gan-as-ssl-paper/base_configs/models/train/tfc_tcgan.yaml \
  run --data ../../gan-as-ssl-paper/base_configs/data_modules/rodrigues_2024/daghar_standardized_balanced_copy/uci/train/config_0.yaml)
```

It should end with `` `Trainer.fit` stopped: `max_epochs=1` reached `` and write a `best.ckpt`.

## Common problems

| Symptom | Fix |
|---|---|
| `ImportError: libGL.so.1` / `libSM` when importing minerva | `apt-get install -y ffmpeg libsm6 libxext6` |
| `FileNotFoundError: ../../standardized_view/...` | The workspace layout is wrong, or the command was not run from `gan-as-ssl-paper/benchmarks`. |
| `numpy` errors after installing something else | Reinstall `numpy==1.23.5` (the experiment runner requires it). |
| DataLoader `bus error` / shared memory | Start the container with `--shm-size 8g --ipc host`. |
