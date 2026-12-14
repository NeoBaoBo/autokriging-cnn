# Reproduction guide

## Environment
- Python 3.12.7 (Anaconda), PyTorch 2.5.1 + CUDA 12.x, NumPy, SciPy, pandas, GSTools 1.7.0.
- GPU used for training: NVIDIA RTX 4070 Ti (12 GB); CPU: 20 cores.
- Training time: about 5 min for 300 epochs on 2606 fields.

## Commands (scripts are in the code release)
1. `python build_manifest_full.py`   # manifest of 2896 spherical fields + 104 held-out
2. `python train_sph_full.py --epochs 300`   # writes runs/sph_full/
3. `python infer_real_v2.py`   # real-orebody inference -> analysis/real_params_v2.json
4. `python make_surpac_params.py`   # -> surpac_params_sphfull.csv + Surpac macro
5. `python timing_bench.py`   # per-stage timing table

## Artifacts
- Trained weights: `runs/sph_full/best_model.pth` (316,656 parameters).
- Training history and per-field predictions: `runs/sph_full/history.csv`,
  `runs/sph_full/per_field.csv`.
- Held-out evaluation: `analysis/` (seed variability, loss at checkpoint, OOD by family,
  paired Surpac comparison).

## Notes
- The synthetic data are regenerated deterministically from the generator seeds; no simulated
  field file is required in the release.
- The drillhole data of the Wunugetushan deposit are confidential and are not included.
