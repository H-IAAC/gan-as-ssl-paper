#!/usr/bin/env python3
"""Aggregate the evaluation metrics of finished runs and rebuild Results.html.

This is a script version of the logic in the ``experiment_visualizer.ipynb``
notebooks that were used for the paper. It:

1. reads every ``generated_executions_*.csv`` execution plan you give it;
2. for every ``evaluate_*`` row, opens ``<execution/root_dir>/metrics_*.yaml``
   and takes the chosen metric (accuracy by default);
3. groups the values as
   ``dataset -> technique_backbone -> finetune type -> training type -> samples per class -> [values]``
   (one value per repetition) and writes ``results_raw.json``;
4. optionally merges extra JSON files with the same layout (lists are concatenated);
5. writes ``results_summary.csv`` (mean / std / n per cell) and an interactive
   Plotly ``Results.html`` with the same layout as the published one.

Examples
--------
Aggregate everything produced by ``run_all.sh``::

    python scripts/build_results.py \
        --plans "$RUNS_DIR"/*/configs/generated_executions_*.csv \
        --out-dir results/my_reproduction

Only rebuild the figure from the paper's own data (no training needed)::

    python scripts/build_results.py --plans --extra-json results/merged.json --out-dir /tmp/paper_fig
"""

import argparse
import copy
import csv
import glob
import json
import os
import sys

import numpy as np
import yaml

SAMPLE_KEYS = ["001", "005", "010", "025", "050", "100", "200", "max"]
DATASETS = ["kuhar", "motionsense", "rw_thigh", "rw_waist", "uci", "wisdm"]

# Best accuracy reported by the DAGHAR benchmark (Table 7 of Napoli et al., 2024),
# drawn as the red dashed "Max - Daghar" line.
DAGHAR_MAX = {
    "kuhar": 0.826, "motionsense": 0.958, "rw_thigh": 0.741,
    "rw_waist": 0.806, "uci": 0.969, "wisdm": 0.903,
}

MODEL_ORDER = [
    "tfc_cnnpff", "tfc_tfc", "tfc_tcgan", "tfc_ttsgan",
    "tfc_tcganTimeEncoder", "tfc_ttsganTimeEncoder",
    "tfc_cnnpfTimeEncoder", "tfc_tfcTimeEncoder",
    "gan_tcgan", "gan_ttsgan",
    "lfr_default", "lfr_cnnpff", "lfr_tcgan", "lfr_ttsgan",
]

PALETTE = [
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442",
    "#000000", "#999999", "#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E",
]

# (legend prefix, line dash, marker, finetune type, training type)
CURVES = [
    ("Supervised", "solid", "star", "full_finetune", "super"),
    ("SSL - Full Finetune", "dash", "square", "full_finetune", "ssl"),
    ("SSL - Freeze", "dot", "circle", "freeze", "ssl"),
]

LABELS = {
    "Supervised - gan_tcgan": "Supervised (tcgan encoder)",
    "Supervised - gan_ttsgan": "Supervised (ttsgan encoder)",
    "Supervised - lfr_cnnpff": "Supervised (cnnpf encoder)",
    "Supervised - lfr_default": "Supervised (LFR default encoder)",
    "Supervised - tfc_cnnpff": "Supervised (TFC with cnnpff encoder)",
    "Supervised - tfc_tfc": "Supervised (TFC with default encoder)",
    "Supervised - tfc_tcgan": "Supervised (TFC with tcgan encoder)",
    "Supervised - tfc_ttsgan": "Supervised (TFC with ttsgan encoder)",
    "SSL - Full Finetune - tfc_tcganTimeEncoder": "SSL - Full Finetune - tfc_tcgan (Time Encoder only)",
    "SSL - Full Finetune - tfc_ttsganTimeEncoder": "SSL - Full Finetune - tfc_ttsgan (Time Encoder only)",
    "SSL - Freeze - tfc_tcganTimeEncoder": "SSL - Freeze - tfc_tcgan (Time Encoder only)",
    "SSL - Freeze - tfc_ttsganTimeEncoder": "SSL - Freeze - tfc_ttsgan (Time Encoder only)",
    "SSL - Full Finetune - tfc_cnnpff": "SSL - Full Finetune - tfc_cnnpff (Complete encoder)",
    "SSL - Full Finetune - tfc_tfc": "SSL - Full Finetune - tfc_default (Complete encoder)",
    "SSL - Freeze - tfc_cnnpff": "SSL - Freeze - tfc_cnnpff (Complete encoder)",
    "SSL - Freeze - tfc_tfc": "SSL - Freeze - tfc_default (Complete encoder)",
    "SSL - Full Finetune - tfc_tcgan": "SSL - Full Finetune - tfc_tcgan (Complete encoder)",
    "SSL - Full Finetune - tfc_ttsgan": "SSL - Full Finetune - tfc_ttsgan (Complete encoder)",
    "SSL - Freeze - tfc_tcgan": "SSL - Freeze - tfc_tcgan (Complete encoder)",
    "SSL - Freeze - tfc_ttsgan": "SSL - Freeze - tfc_ttsgan (Complete encoder)",
}

# Curves that do not exist / were not part of the comparison.
HIDDEN = {
    "Supervised - lfr_ttsgan", "Supervised - lfr_tcgan",
    "Supervised - tfc_tcganTimeEncoder", "Supervised - tfc_ttsganTimeEncoder",
    "Supervised - tfc_cnnpfTimeEncoder", "Supervised - tfc_tfcTimeEncoder",
}


def read_metric(root_dir, metric):
    files = sorted(glob.glob(os.path.join(root_dir, "metrics_*.yaml")))
    if not files:
        return None
    with open(files[0]) as fh:
        return yaml.safe_load(fh)["classification"][metric][0]


def aggregate(plan_paths, metric):
    book, missing = {}, 0
    for plan in plan_paths:
        with open(plan, newline="") as fh:
            rows = list(csv.DictReader(fh))
        by_uid = {r["execution/uid"]: r for r in rows}
        for r in rows:
            exec_id = r["execution/id"]
            if not exec_id.startswith("evaluate_"):
                continue
            # evaluate_<technique>_<backbone>_<ssl|super>_<repetition>
            technique, backbone, training, _rep = exec_id.split("_")[1:]
            parent = by_uid[r["backbone/load_from_uid"]]  # the finetune / supervised run
            kind, size = parent["data/override_id"].split("_")[1:]
            size = "max" if kind == "perc" else size
            finetune = r["model/override_id"]
            if finetune in ("", "no_override"):
                finetune = "full_finetune"
            value = read_metric(r["execution/root_dir"], metric)
            if value is None:
                missing += 1
                continue
            (book.setdefault(r["data/dataset"], {})
                 .setdefault(f"{technique}_{backbone}", {})
                 .setdefault(finetune, {})
                 .setdefault(training, {})
                 .setdefault(size, [])
                 .append(value))
    if missing:
        print(f"[warn] {missing} evaluate runs have no metrics file yet (not finished or failed).",
              file=sys.stderr)
    return book


def merge(d1, d2):
    out = copy.deepcopy(d1)
    for k, v in d2.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = merge(out[k], v)
        elif k in out and isinstance(out[k], list) and isinstance(v, list):
            out[k] = out[k] + v
        else:
            out[k] = copy.deepcopy(v)
    return out


def iter_cells(book):
    for ds, models in book.items():
        for model, fts in models.items():
            for ft, trs in fts.items():
                for tr, sizes in trs.items():
                    for size, vals in sizes.items():
                        yield ds, model, ft, tr, size, vals


def write_summary(book, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "model", "finetune", "training", "samples_per_class",
                    "mean", "std", "n"])
        for ds, model, ft, tr, size, vals in sorted(iter_cells(book)):
            w.writerow([ds, model, ft, tr, size, f"{np.mean(vals):.4f}",
                        f"{np.std(vals):.4f}", len(vals)])


def plot(book, path):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(MODEL_ORDER)}
    models = MODEL_ORDER + sorted({m for d in book.values() for m in d} - set(MODEL_ORDER))
    x = [1, 5, 10, 25, 50, 100, 200, "max"]
    fig = make_subplots(rows=2, cols=3, subplot_titles=[d.capitalize() for d in DATASETS])
    seen = set()
    for idx, ds in enumerate(DATASETS):
        row, col = idx // 3 + 1, idx % 3 + 1
        for prefix, dash, marker, ft, tr in CURVES:
            for model in models:
                raw = f"{prefix} - {model}"
                if raw in HIDDEN:
                    continue
                label = LABELS.get(raw, raw)
                means, stds = [], []
                for k in SAMPLE_KEYS:
                    vals = book.get(ds, {}).get(model, {}).get(ft, {}).get(tr, {}).get(k)
                    means.append(float(np.mean(vals)) if vals else np.nan)
                    stds.append(float(np.std(vals)) if vals else 0.0)
                if all(np.isnan(means)):
                    continue
                fig.add_trace(go.Scatter(
                    x=x, y=means, error_y=dict(type="data", array=stds, visible=True),
                    mode="lines+markers", name=label, marker_symbol=marker,
                    line=dict(dash=dash, color=colors.get(model)),
                    showlegend=label not in seen, legendgroup=label), row=row, col=col)
                seen.add(label)
        if ds in DAGHAR_MAX:
            fig.add_hline(y=DAGHAR_MAX[ds], line=dict(color="red", dash="dash"), row=row, col=col,
                          annotation_text="Max - Daghar", annotation_position="top right")
    fig.update_yaxes(title="Accuracy", range=[0, 1])
    fig.update_xaxes(title="Samples per class", type="category",
                     categoryorder="array", categoryarray=x)
    fig.update_layout(height=900, width=1500, title_text="Resultados por Dataset",
                      legend=dict(orientation="h", y=-0.2))
    fig.write_html(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", nargs="*", default=[],
                    help="generated_executions_*.csv files to aggregate (globs are expanded by the shell)")
    ap.add_argument("--extra-json", nargs="*", default=[],
                    help="results_raw.json / merged.json files to merge into the aggregation")
    ap.add_argument("--metric", default="accuracy",
                    help="accuracy, balanced_accuracy, f1_score_macro, f1_score_micro, precision, recall")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    book = aggregate(args.plans, args.metric)
    with open(os.path.join(args.out_dir, "results_raw.json"), "w") as fh:
        json.dump(book, fh, indent=4)
    for extra in args.extra_json:
        with open(extra) as fh:
            book = merge(json.load(fh), book)
    with open(os.path.join(args.out_dir, "merged.json"), "w") as fh:
        json.dump(book, fh, indent=4)
    write_summary(book, os.path.join(args.out_dir, "results_summary.csv"))
    plot(book, os.path.join(args.out_dir, "Results.html"))
    n = sum(len(v) for *_, v in iter_cells(book))
    print(f"{n} metric values aggregated -> {args.out_dir}/(results_raw.json, merged.json, "
          f"results_summary.csv, Results.html)")


if __name__ == "__main__":
    main()
