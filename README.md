# VoPT

**Value-of-Prediction Scheduling for Multi-Vehicle Trajectory Prediction**

VoPT ranks vehicles for updates from an interaction-aware predictor under a call budget. Other vehicles use refreshed cached trajectories or a fast kinematic forecast.

## Setup

Use Python 3.10 or 3.11 with PyTorch. Run these commands from the repository root. The [STDAN](https://github.com/xbchen82/stdan) checkout supplies the slow predictor architecture.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/xbchen82/stdan.git external/stdan
git -C external/stdan checkout fc4a03152201a683b1d97fc6cdd3212389645aa7
```

## Data

- [NGSIM](https://doi.org/10.21949/1504477) — Place the US-101 and I-80 splits in `data/NGSIM/`. Use the 50-column `traj` and `tracks` format from [STDAN](https://github.com/xbchen82/stdan#the-ngsim-dataset).
- [highD](https://levelxdata.com/highd-dataset/) — Request v1.0 from the provider and follow its non-commercial terms. Run `python convert_highd.py --raw /path/to/highd-dataset-v1.0.zip` to create `data/highD/`. Add `--splits test` for evaluation only.

Evaluation requires `TestSet.mat`. Training uses `ValSet.mat` and, for highD or full training, `TrainSet.mat`.

## Evaluation

```bash
python evaluate.py --dataset NGSIM --device cuda --budgets 0.05
python evaluate.py --dataset highD --device cuda --budgets 0.05
```

Use `--device cpu` for CPU replay. Omit `--budgets` for all eight budgets. Each file in `checkpoints/` contains the predictor, refresh networks and three VoP-Former seeds. The last row averages their individual metrics.

The test sampler draws 2,000 windows of 50 frames with seed 8 after excluding observers drawn with seed 7. ADE pools target steps and w-ADE weights them by risk.

## Training

```bash
python train.py --dataset NGSIM --out runs/ngsim
python evaluate.py --dataset NGSIM --weights runs/ngsim/NGSIM.pt --device cuda
```

Replace `NGSIM` with `highD` to switch datasets. Training fits the scheduler using the supplied predictor and refresher. Add `--full` to train those components first with the fixed reuse teacher. Choose a new output directory for each run.
