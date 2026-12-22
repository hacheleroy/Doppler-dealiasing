#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python spectra.py --jobs "${JOBS:-2}"
python -m unittest -v
python analyze.py
python plots.py
