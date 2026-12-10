# benchmarks/ — experiment runner (vendored from Minerva-Exps)

These files are an unmodified copy of the experiment runner from
[discovery-unicamp/Minerva-Exps](https://github.com/discovery-unicamp/Minerva-Exps),
so this repository runs on its own, without cloning Minerva-Exps.

| File | Role |
|---|---|
| `execution_planner.py` | expands an experiments CSV + overrides + `base_configs/` into a plan CSV (one row per run) |
| `submit_it.py` | runs every row of a plan on a local Ray cluster, respecting dependencies |
| `check_run_status.py` | summarizes the status of a plan CSV |

Source: branch `28-experiment-for-gans-finetune-and-pre-training`,
commit `5a2848931a136282222c5f3b053495f17028f832` (files `benchmarks/*.py`).
License: MIT, Copyright (c) 2024 discovery-unicamp — see [LICENSE](LICENSE).

`scripts/run_experiment.sh` runs these scripts **from this folder**. The relative data paths in
`base_configs/` (`../../standardized_view/...`, `../../CPC_daghar_data/...`) are resolved from
here, so `gan-as-ssl-paper/` must sit next to `standardized_view/` and `CPC_daghar_data/`.
