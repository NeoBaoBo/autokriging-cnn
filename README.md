# AutoKriging-CNN: directional range estimation of 3D spherical variograms

Code and trained weights for the manuscript

> **Directional Range Estimation of 3D Spherical Variograms Using a Convolutional Neural Network for Automated Kriging Parameterization**
> Yanpeng Wang, Yunsen Wang*, Haitao Zhang
> *Applied Sciences* (MDPI), manuscript ID `applsci-4703158`
> *Corresponding author: Yunsen Wang (wangyunsen@mail.neu.edu.cn)*

This repository is the accompanying code release for the revision. It contains the trained
checkpoint, an executable inference example, the retraining scripts, the interpolation-operator
ablation, and the analysis tables behind the reported numbers.

## What is in this release

| Path | Description |
|---|---|
| `model.py` | The 3D CNN (`RangeNet`: (2, 32, 32, 32) → 64 directional ranges), the Fibonacci direction sampler, and the positive-definite tensor fit (Cholesky parameterization) that recovers axis lengths and principal orientations |
| `random_field_generator.py` | Synthetic field generator (anisotropic 3D random fields via GSTools, simulated drillholes, IDW voxelization, 64-direction range labels); the IDW helper handles `k = 1` correctly |
| `example/run_inference.py` | Executable inference example on `example/case_000000` (one synthetic case); prints the predicted directional ranges, predicted and true axes, relative errors and the major-axis orientation |
| `example/case_000000/` | One example case: `idw_grid.npy`, `mask_grid.npy`, `ranges.npy`, `drillholes.csv`, `parameters.json` |
| `weights/best_model.pth` | Trained checkpoint of the spherical-only model (seed 42, selected epoch 240) used for the results in the paper |
| `weights/seeds/` | The other three training seeds (43, 44, 45): checkpoints and evaluation reports used for the seed-variability statistics |
| `weights/eval_report.json`, `history.csv`, `per_field.csv`, `train.log` | Evaluation report on the 104 held-out fields, training history and per-field errors |
| `training/` | Retraining pipeline: `gen_spherical.py` (spherical-field generator), `build_manifest_full.py` (2606/289/104 split), `train_sph_full.py` (training), `common.py` (shared utilities), `ood_eval.py`, `aggregate_seeds.py`, `loss_at_checkpoint.py`, `timing_bench.py` |
| `ablation/` | Nine-operator interpolation ablation: `ablate.py`, `common.py`, `gen_ablation_data.py`, `train_fast.py`, `analyze.py`, `compare_models.py`, `plot_results.py`, trained ablation models (`models/`) and saved per-case results (`results/`) |
| `analysis/` | Tables behind the paper numbers: seed variability, loss at the checkpoint, timings, paired estimates, Surpac validation, hole spacing, applicability statistics, single-structure benchmark |
| `AutoKrigingNN.py`, `CNN_train.py` | Original v10 model and training script, kept for reference |
| `docs/` | Original documentation of the v10 release |
| `supplementary/` | Supplementary Tables S1–S6 and the Surpac macro (also submitted with the paper) |
| `LICENSE` | MIT License |

## Quick start

```bash
pip install -r requirements.txt
python example/run_inference.py
```

The example loads `weights/best_model.pth`, z-scores the valid voxels of
`example/case_000000` exactly as in training, predicts the 64 directional ranges, fits the
positive-definite tensor and compares the recovered axes with the generating parameters.

Reference output for `case_000000` (CPU):

```
predicted 64 directional ranges: min 46.9  max 78.8  median 66.4 m
predicted axes (major/intermediate/minor, model units): 80.5 / 75.6 / 47.8
true axes      (major/intermediate/minor, model units): 79.7 / 73.9 / 46.7
relative axis errors: 1.0% / 2.3% / 2.4%  (major / intermediate / minor)
```

Field scale = model scale × 3; the training fields are the deposit geometry scaled by 1/3.

## Reproducing training

`training/` expects two data directories under `training/`:

- `synthetic_data_v10/`: the earlier mixed-family dataset (3000 cases, 1000 of them spherical);
- `synthetic_data_sph/`: the 2000 newly generated spherical fields (`gen_spherical.py`).

`build_manifest_full.py` then writes `manifest_full.json` with 2896 training/validation fields
(9:1 → 2606 training, 289 validation) plus the 104 held-out spherical fields of the earlier test
split, and `train_sph_full.py` trains the model (300 epochs, AdamW, cosine annealing, MSE over
64 directional ranges), saving `runs/<tag>/best_model.pth`.

The full synthetic dataset is several GB and is not stored in the repository; it is regenerated
by the generator with fixed seeds. The real drillhole data of the Wunugetushan Cu–Mo deposit are
not included because of the commercial confidentiality of the mine.

## Ablation

`ablation/ablate.py` re-voxelizes the same drillhole samples with nine interpolation operators
and evaluates the trained models; `ablation/results/` holds the saved per-case and summary tables
reported in the paper (Table 5 and Figure 9).

## Data availability

The source code, synthetic generator and training scripts are released under the MIT License.
The trained checkpoint and a representative example dataset are included here. The real
drillhole data of the Wunugetushan Cu–Mo deposit belong to China National Gold Group Inner
Mongolia Mining Co., Ltd. and are available from the corresponding author on reasonable request
and subject to the approval of the company. Supplementary Tables S1–S6 accompany the manuscript.
