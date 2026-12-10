# 1. Reading the results (`Results.html`)

`Results.html` is a self-contained interactive Plotly page: open it in any browser,
no installation needed. It shows **every** configuration evaluated in the paper; the
table in the main README is a subset of it.

## Layout

* **6 panels**, one per DAGHAR dataset: KuHar, MotionSense, RealWorld-thigh,
  RealWorld-waist, UCI, WISDM.
* **x axis — samples per class** used to train the classifier: 1, 5, 10, 25, 50, 100,
  200 and `max` (the whole training set). The axis is *categorical*: points are equally
  spaced even though the values are not.
* **y axis — test accuracy** (0 to 1) on the test split of the same dataset.
* **Each point** is the **mean over 5 repetitions**; the **error bar is the standard
  deviation** of those 5 values (population std, `numpy.std`).
* **Red dashed line "Max - Daghar"**: best accuracy reported for that dataset by the
  DAGHAR benchmark (Napoli et al., 2024, Table 7), a fully supervised reference.

## What the line style means (training protocol)

| Line | Marker | Legend prefix | Meaning |
|---|---|---|---|
| solid | star | `Supervised ...` | Same architecture trained **from scratch**, no pre-training. Baseline. |
| dashed | square | `SSL - Full Finetune - ...` | Encoder **pre-trained** with the SSL method, then **all** weights fine-tuned. |
| dotted | circle | `SSL - Freeze - ...` | Encoder pre-trained and **frozen**; only the classification head is trained (quality of the representation alone). |

The SSL curves are the ones that answer the paper's question. If an SSL curve is above the
`Supervised` curve of the same encoder, the pre-training helped. The gap is usually
largest with few samples per class.

## What the color means (model = pre-training method + encoder)

The names follow `<method>_<encoder>`:

| Name in legend | Pre-training (SSL) method | Encoder used for fine-tuning |
|---|---|---|
| `gan_tcgan` / `tcgan` | TCGAN adversarial training | TCGAN discriminator (CNN) |
| `gan_ttsgan` / `ttsgan` | TTSGAN adversarial training | TTSGAN discriminator (Transformer) |
| `tfc_tfc` → `tfc_default (Complete encoder)` | TFC | original TFC backbone (time + frequency branches) |
| `tfc_cnnpff (Complete encoder)` | TFC | TFC with CNN-PFF branches (time + frequency) |
| `tfc_tcgan (Complete encoder)` | TFC | TFC with TCGAN-discriminator branches |
| `tfc_ttsgan (Complete encoder)` | TFC | TFC with TTSGAN-discriminator branches |
| `... (Time Encoder only)` / `...TimeEncoder` | TFC | only the **time** branch of the TFC model above is kept for fine-tuning |
| `lfr_default` | LFR | original LFR encoder |
| `lfr_cnnpff` | LFR | CNN-PFF |
| `lfr_tcgan`, `lfr_ttsgan` | LFR | TCGAN / TTSGAN discriminator |

`Supervised (X encoder)` is the supervised baseline with encoder X.

### Mapping to the table in the main README

All columns of that table are **SSL - Full Finetune** curves:

| README column | Curve in `Results.html` |
|---|---|
| TCGAN | `SSL - Full Finetune - gan_tcgan` |
| TTSGAN | `SSL - Full Finetune - gan_ttsgan` |
| TFC | `SSL - Full Finetune - tfc_cnnpfTimeEncoder` |
| LFR | `SSL - Full Finetune - lfr_cnnpff` |

Example: KuHar, 1 sample/class, TCGAN → 0.460 ± 0.038 in both places.

## Using the page

* **Hover** a point to see its value.
* **Click** a legend entry to hide/show that curve **in all 6 panels at once**;
  **double-click** it to show only that curve (double-click again to restore everything).
  With 36 curves, start by double-clicking one curve and then add the others you want
  to compare.
* **Drag** to zoom; **double-click** inside a panel to reset the zoom.
* The camera icon (top right) saves the current view as PNG.

## The numbers behind the figure

You do not need to read values off the plot:

* [`results/results_summary.csv`](../results/results_summary.csv) — one row per
  `dataset, model, finetune (full_finetune|freeze), training (ssl|super), samples_per_class`
  with `mean`, `std` and `n` (number of repetitions). Open it in a spreadsheet and filter.
* [`results/merged.json`](../results/merged.json) — the raw values of each repetition,
  nested as `dataset → model → finetune → training → samples_per_class → [5 accuracies]`.

To rebuild the page from these values (e.g. after changing colors or labels in
`scripts/build_results.py`), no GPU is needed:

```bash
python scripts/build_results.py --extra-json results/merged.json --out-dir /tmp/figure
```

To use another metric (balanced accuracy, macro-F1, ...) you need the training logs,
see [03_running_experiments.md](03_running_experiments.md#5-aggregating-the-results).
