#!/usr/bin/env bash
# Execute inside the official Simvia code_aster image, after preparing the input.
set -eo pipefail
cd "$(dirname "$0")"
source /opt/activate.sh
export LC_ALL=C.UTF-8 LANG=C.UTF-8 LANGUAGE=fr
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for prog in run_aster mfront g++ make; do command -v "$prog"; done
run_aster --version
mfront --version
export CXX="$PWD/cxx20.sh"
mfront --obuild --interface=generic BenchmarkPerzyna.mfront
run_aster study.export > run.log 2>&1 || { tail -100 run.log; exit 1; }
