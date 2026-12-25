# Telemetry evaluation checks

Run the following in this directory with Python 3.10+ and assertions enabled.

    sha256sum -c SHA256SUMS
    python3 verify.py > actual.txt
    diff -u verified.txt actual.txt

The selected checks cover 18,000 scheduled modeled observations, 12 recorded 8 Hz SITL flights and a separate late-start diagnostic. The condensed observations ledger retains identifiers, labels, timeliness and predictions. The combined ledger uses frozen class decisions and a separate advisory score. The nine-feature diagnostic in predictions.csv.gz uses the archived decisions in decisions.csv.gz. Binary warnings do not assign attack classes. The earlier 200-mission benchmark is excluded because its original traces and matching source are unavailable.

## Replay from recorded frames

Use a clean checkout of 14931107e069a9cfabef6a614cf79e165871ef33 as REPO. Follow the [recording guide](../sitl-robustness/) at fd5119b5e28a9af975a05021d4f0c25a6d7dca14 to create REC containing train, validation, test and experiment.py. See rerun.txt for package versions. Use a fresh directory and a trusted checkpoint.

    SUP="$PWD"
    OUT=$(mktemp -d)
    export PYTHONPATH="$REPO/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    (cd "$REPO" && sha256sum -c "$SUP/core.sha256")
    python frozen_sitl.py "$REPO" "$REC/test" "$OUT/frozen"
    diff <(gzip -dc frozen.csv.gz) <(gzip -dc "$OUT/frozen/predictions.csv.gz")
    cmp timer.csv "$OUT/frozen/timer.csv"

The same-workspace rerun matched all 16,128 predictions, counts and timer rows. This does not establish independent team reproduction. For the separate synthetic evaluation use bash evaluate_synthetic.sh "$REPO" "$OUT/synthetic". Host timing can vary. To repeat the recording diagnostic run the following before patching.

    (cd "$REC" && PYTHONPATH="$REC:$REPO/src" python "$SUP/anomaly.py" "$OUT/anomaly" "$SUP/decisions.csv.gz")

## Optional post hoc advisory

Only in a disposable checkout, apply the patch and fit a new local artifact. The original supervised models stay frozen.

    git -C "$REPO" apply "$SUP/advisory.patch"
    export ACPDAD_ADVISORY="$OUT/advisory.joblib"
    python fit.py "$REC" "$ACPDAD_ADVISORY"
    python eval.py "$REPO" "$REC/test" "$OUT/combined" "$SUP/frozen.csv.gz"

The optional proxy.py loopback check requires SITL_MODEL pointing at models/sitl and SITL_ASSETS containing arducopter and copter.parm. Pass the executable path of mavproxy.py. The passive listener on port 14600 checks message delivery only. See forwarding.txt for the separate rerun.
