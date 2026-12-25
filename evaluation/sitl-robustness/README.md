# SITL detector robustness evaluation

This directory contains the offline evaluation of ACPDAD under display noise and message reordering. The study builds on the [ACPDAD SITL controller](../../src/acpdad/sitl/controller.py) at revision `14931107e069a9cfabef6a614cf79e165871ef33`. The [core workflows](../../README.md) retain their original models, datasets and benchmarks.

![Offline receiver with a separate unscored silence timer](figures/architecture.png)

The capture script uses the original mission controller over local TCP. A hook records telemetry before command filtering. The frozen source snapshot includes the core adapter for provenance. The study instead decodes the archived frames in [data.py](analysis/data.py) and derives features in [learn.py](analysis/learn.py). It does not load either core checkpoint. The [timer implementation](plots/monitor.py) documents a separate receiver path. Its warnings never enter these predictions. No live attack or physical flight is required.

## Reproduce locally

Use Linux, Bash, GNU coreutils, Python 3.12 (tested with 3.12.16) and the Liberation Serif regular and bold fonts. The evaluation environment is separate from the repository's core dependencies. From the repository root run

```bash
cd evaluation/sitl-robustness
python3.12 reproduce.py verify
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py plots
.venv/bin/python reproduce.py full
```

- **verify** checks the input manifest using only the Python standard library.
- **plots** uses frozen predictions, recomputes confusion matrices and class metrics, and checks the four metric exports. It skips training.
- **full** unpacks all recordings, checks input locks, refits the study models, evaluates both test partitions, independently decodes source fields, compares 16 outputs, checks the separate factorial predictions and contrasts, and runs the plots check. Gzip comparisons use decompressed bytes. Leave Python assertions enabled. Numeric libraries and platform differences can affect exact comparisons.

Each analysis creates a new ignored `run-*` directory and prints its path. Find figures under its `paper/`, output tables under `results/` and `followresults/`, and the audit and paired contrast in the run root. An additional noise curve is generated for inspection. The offline workflow needs neither a simulator binary nor a network connection after setup. Archived capture scripts are retained for provenance. The firmware binary is excluded.

## Study design

| Recording archive | Flights | Purpose |
|---|---:|---|
| train.zip | 12 | Model fitting at 8 Hz |
| validation.zip | 12 | Validation and rule thresholds at 8 Hz |
| test.zip | 24 | Primary evaluation, 12 at 8 Hz and six each at 4 and 2 Hz |
| follow-test.zip | 12 | Separate post hoc follow-up at 8 Hz |

All are simulated flights. Each archived position can appear under several offline conditions. These variants share a flight and are not independent trials. [Primary protocol](analysis/protocol.txt) and [follow-up protocol](analysis/follow/protocol.txt) describe the comparisons. The development flights were retained from earlier work. Separate recordings were collected for primary testing and follow-up. Stored predictions support an exploratory factorial comparison. The locks document local inputs and have no external preregistration timestamp.

The original two-second prefix supplies timing parameters. Six timing inputs and three physical inputs feed logistic regression or histogram gradient boosting. Rules serve as baselines. Extended boosting adds two timestamp repeat features. The outcomes are 0 benign, 1 replay and 2 false data injection (FDI). They describe simulated perturbations. They cannot establish intent.

## Results and interpretation

- [Primary model comparison](analysis/reference/results/models.csv) and [follow-up model comparison](analysis/reference/followresults/models.csv) report mean within-flight macro recall by rate. [Class metrics](metrics/metrics.csv) use pooled primary 8 Hz confusion counts. [Per-flight matrices](analysis/reference/results/per_flight.csv) retain the original observations by flight and method.
- [Sensitivity](metrics/points.csv), [follow-up comparison](metrics/follow_counts.csv) and [late-start diagnostic](metrics/late_start.csv) report the denominators or counts underlying the post hoc analysis. [Flight inventory](analysis/reference/audit.csv) gives raw frame hashes. Simulator log paths have had the host workspace prefix removed, with the corresponding process-log checksums updated. Flight and control records remain byte-identical.
- H0 and L0 are base boosting and logistic regression. H5 and L5 add synthetic display noise. T5, P5 and M5 are timing only, physical only and no memory. HX and LX expand training. HD adds repeat features. Rule codes are reversal (ordering), peak (high-water), fixed (fixed age), late (relative age), latch (memory), low (lower threshold) and dup (duplicate).
- In the separate follow-up, HX improved over H5 by [17.24 percentage points](analysis/reference/contrast.json) in macro recall. Benign reordering and smaller offsets changed together. The [post hoc factorial comparison](factorial/summary.csv) varies the two additions separately on the same follow-up flights. Offsets alone yielded 95.78% macro recall and reordering alone yielded 92.39%. Training sizes differ across conditions. These are exploratory comparisons. HX, LX and HD each detected zero of 1,920 late-start replay positions. The results do not estimate whole-project accuracy, live radio performance or flight safety.

The [five vector figures](figures/) and [plotting script](plots/plots.py) document the evaluation. A repeat run in the original software environment reproduced the archived numerical outputs. Independent reproduction by the author team remains pending.
