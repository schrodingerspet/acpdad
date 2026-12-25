set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c analysis.lock
sha256sum -c follow.lock
python experiment.py results
sha256sum -c calibration.lock
python experiment.py results --test
python summarize.py results
python extend.py followresults
python follow_summary.py followresults
python inspect_results.py
