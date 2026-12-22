# Audited evaluation of rail surface defect image classifiers

Code, split manifests and results for the paper *"An audited evaluation of rail surface defect image
classifiers from low-cost track video: frames, scene groups, and held-out recordings"*.

## Data
Images are **not** redistributed here. Download the Railway Track Surface Faults dataset (Mendeley Data, V2):
https://doi.org/10.17632/8hxtgyyxrw.2

## Contents
| Path | Content |
|---|---|
| `railfsl/` | audit, training, evaluation and aggregation code |
| `data/index.csv` | one row per image: path, label, perceptual hash, connected group |
| `splits/random`, `splits/group`, `splits/video` | fold indices for Protocols A, B and C (`idx` in `index.csv`) |
| `results/runs/` | configuration, metrics and predictions of each run |
| `results/tables/` | aggregated tables |
| `results/logs/` | training logs |
| `scripts/table4_stats.py` | per-recording image statistics (Table 4) |
| `notebooks/` | Kaggle and Colab notebooks (outputs removed) |

## Usage
```bash
pip install -r requirements.txt
export RAIL_DATA="/path/to/Railway Track Surface Faults Dataset"
export RAIL_WORK=./work
python -m railfsl audit          # grouping and splits
python -m railfsl plan sup_main  # one experiment plan
bash run_all.sh                  # core plans and aggregation (GPU required)
```
`scripts/table4_stats.py` has its own `DATA_ROOT` setting at the top of the file.

## Notes
* Trained weights are not included.
* Re-training on different hardware or library versions may give slightly different numbers.
* The reported runs used Tesla T4 GPUs; YOLO runs used Ultralytics 8.4.180 and PyTorch 2.11.0.

## Licence
MIT for the code (see `LICENSE`). The dataset keeps its own licence.
