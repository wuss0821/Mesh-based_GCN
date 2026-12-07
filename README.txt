TCN-GCN source and dataset bundle
=================================

Default configuration
---------------------
Model: TCN-GCN; interchangeable with GRU-GCN and LSTM-GCN
Historical input: 24 hourly states
Forecast horizon: 1 h
Available forecast horizons: 1, 3, 12 h
Output and supervision: every future step
Spatial coverage: every mesh node
Historical variables: water level and bathymetry
Future forcing: two wind components and air pressure
Loss: full-grid multi-step mean squared error by default
Checkpoint selection: Score; ValRMSE and PeakRMSE checkpoints also saved
Maximum epochs: 200; early-stopping patience: 25

Dataset
-------
data/fvcom/ contains 105 event files: 73 training, 16 validation, 16 test.
data/air_pressure/ contains 40 pressure files organized by year.
The loader matches event-specific pressure first, then yearly pressure.
The split lists are in config.py. Paths are resolved relative to this folder.

Files
-----
config.py          Configuration and event splits
dataset.py         Loading, normalization, graphs, and sliding windows
model.py           Temporal encoders and graph network
train.py           Training, validation, and test evaluation
predict.py         All-node inference and result export; no plotting
metrics.py         Streaming physical-unit evaluation
verify.py          CPU smoke tests and data-path checks
requirements.txt   Local verification environment dependencies

Training
--------
Use Python with the dependencies in requirements.txt. The local checks use
Python 3.8. Install a PyTorch build appropriate for the target CPU/CUDA setup.

  python train.py
  python train.py --horizon 3
  python train.py --horizon 12
  python train.py --model gru_gcn --horizon 3
  python train.py --model lstm_gcn --horizon 12
  python train.py --device cpu

The horizon option updates the forecast lead, future forcing length, and
output length together. Each command trains one model. At 1 h, the output
contains a single target step. Training and test batch sizes must be one
for node-wise high-water thresholds.

Outputs default to runs/<model>_<horizon>h_multistep/. Use --output-dir for
a different location. Reusing a run directory can overwrite outputs.
The trainer is not an optimizer-state resume system.

Each run saves experiment_config.json, its training-fitted normalization
parameters, Score/ValRMSE/PeakRMSE weights, and physical full-grid test metrics.
No pretrained weights are included and no training is launched by setup.

Evaluation
----------
Training validation metrics and Score use normalized targets, all mesh nodes,
and all output steps. Quantile thresholds are fitted per node from final-step
training targets. Physical-unit test reports contain pooled all-step metrics,
per-step metrics, and final-lead metrics. All-node samples are pooled; events
are not reweighted to equal influence.

Prediction
----------
  python predict.py --model tcn_gcn --horizon 1
  python predict.py --model gru_gcn --horizon 3
  python predict.py --model lstm_gcn --horizon 12 --run-dir PATH_TO_RUN
  python predict.py --device cpu

Prediction reads the saved configuration, normalization parameters and all
three checkpoints. For every test event it exports final-lead physical water
levels at every node and node-wise metrics. No figures are generated.
NPZ arrays have shape [valid target times, mesh nodes]. Zero-based array
indices and one-based FVCOM node IDs are both included. Output files are
written under prediction_all_nodes in the run directory. Existing files
with the same names can be overwritten.

Checks
------
  python verify.py
  python train.py --help
  python predict.py --help

Verification results are printed to the terminal; no report directory is created.
