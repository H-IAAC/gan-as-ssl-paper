#!/usr/bin/env bash
# Prepares everything needed to reproduce the paper, from scratch.
#
#   bash scripts/setup_environment.sh
#
# Result (WORKSPACE defaults to the folder that contains gan-as-ssl-paper/):
#
#   $WORKSPACE/
#   ├── gan-as-ssl-paper/     <- this folder (configs, scripts, docs, models/, benchmarks/ = experiment runner)
#   ├── Minerva/              <- the "minerva" Python library (models, data modules, pipelines)
#   ├── standardized_view/    <- DAGHAR standardized view (fine-tuning / evaluation data)
#   └── CPC_daghar_data/      <- DAGHAR in per-user CSVs (pre-training data, built from standardized_view)
#
# The data paths inside base_configs/ are relative ("../../standardized_view/..."),
# resolved from $WORKSPACE/gan-as-ssl-paper/benchmarks. Keep this layout.
#
# Environment variables you may override:
#   WORKSPACE          where everything is placed
#   MINERVA_REF        branch / tag / commit of Minerva (default: d2fd0d8 = tag v0.3.11-beta)
#   SKIP_PIP=1         do not install Python packages
#   SKIP_DATA=1        do not download data
set -euo pipefail

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="${WORKSPACE:-$(dirname "$PAPER_DIR")}"
MINERVA_URL="${MINERVA_URL:-https://github.com/discovery-unicamp/Minerva.git}"
MINERVA_REF="${MINERVA_REF:-d2fd0d8}"   # public Minerva, tag v0.3.11-beta
DAGHAR_URL="https://zenodo.org/records/13987073/files/standardized_view.zip?download=1"

log() { printf '\n\033[1;34m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }

log "Workspace: $WORKSPACE"
mkdir -p "$WORKSPACE"
cd "$WORKSPACE"

# 1. Source code -----------------------------------------------------------
clone() {  # url dir ref
  if [ -d "$2/.git" ]; then
    log "$2 already exists, keeping it (current: $(git -C "$2" rev-parse --short HEAD))"
  else
    log "Cloning $2 ($3)"
    git clone "$1" "$2"
    git -C "$2" checkout "$3"
  fi
}
clone "$MINERVA_URL" Minerva "$MINERVA_REF"

# 2. Python packages -------------------------------------------------------
if [ "${SKIP_PIP:-0}" != "1" ]; then
  log "Installing Python packages"
  python -m pip install --upgrade pip "setuptools<81" wheel   # minerva uses pkg_resources
  python -m pip install -e "$WORKSPACE/Minerva"
  python -m pip install -e "$PAPER_DIR/models"   # TCGAN/TTSGAN/LFR code used in the paper
  python -m pip install -r "$PAPER_DIR/requirements-paper.txt"
  # OpenCV (pulled by minerva) needs these system libraries on slim images.
  if command -v apt-get >/dev/null 2>&1; then
    SUDO=""; [ "$(id -u)" != "0" ] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"
    $SUDO apt-get update -y && $SUDO apt-get install -y ffmpeg libsm6 libxext6 \
      || warn "Could not install ffmpeg/libsm6/libxext6. Install them if 'import cv2' fails."
  fi
fi

# 3. Data ------------------------------------------------------------------
if [ "${SKIP_DATA:-0}" != "1" ]; then
  if [ -d "$WORKSPACE/standardized_view/KuHar" ]; then
    log "standardized_view already present"
  else
    log "Downloading DAGHAR standardized view from Zenodo (~190 MB)"
    curl -L --fail -o "$WORKSPACE/standardized_view.zip" "$DAGHAR_URL"
    unzip -q -o "$WORKSPACE/standardized_view.zip" -d "$WORKSPACE"
    rm -f "$WORKSPACE/standardized_view.zip"
  fi

  if [ -d "$WORKSPACE/CPC_daghar_data/kuhar/train" ]; then
    log "CPC_daghar_data already present"
  else
    log "Building CPC_daghar_data/ (pre-training data) from standardized_view/"
    python "$PAPER_DIR/scripts/make_cpc_daghar_data.py" \
      --src "$WORKSPACE/standardized_view" --dst "$WORKSPACE/CPC_daghar_data"
  fi
fi

# 4. Sanity checks ---------------------------------------------------------
log "Sanity checks"
python - <<'EOF'
import importlib
for mod in ["minerva", "gan_ssl_models.gans", "gan_ssl_models.lfr", "torch", "lightning", "ray", "pandasql", "sqlitedict", "plotly"]:
    m = importlib.import_module(mod)
    print(f"  {mod:<11} {getattr(m, '__version__', 'ok')}")
import torch
print(f"  CUDA available: {torch.cuda.is_available()} "
      f"({torch.cuda.device_count()} GPU(s))")
EOF
for d in standardized_view/KuHar standardized_view/MotionSense standardized_view/RealWorld_thigh \
         standardized_view/RealWorld_waist standardized_view/UCI standardized_view/WISDM \
         CPC_daghar_data/kuhar CPC_daghar_data/motion CPC_daghar_data/rw-tight \
         CPC_daghar_data/rw-waist CPC_daghar_data/uci CPC_daghar_data/wisdm; do
  [ -d "$WORKSPACE/$d" ] && echo "  [ok]      $d" || echo "  [MISSING] $d"
done
log "Done. Next: bash $PAPER_DIR/scripts/run_all.sh --dry-run"
