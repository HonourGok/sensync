# Drone or bird, with a camera that may be broken (AVID)

Thermal + visible video of drones and birds ([AVID](https://huggingface.co/datasets/Dharini24/AVID), 115 videos, 320 x 256). The system must **find** the target and
**name** it, keep working when a camera fails, and say "not sure" when it should. The plan and every later change to it, with times, are in [PLAN.md](PLAN.md) (Turkish).
All tables: [`results/`](results) (`gpu_*` = run A, `cpu_*` = run B).

## 1. The official split measures the place, not the target
Drones and birds were mostly filmed at different places. A simple classifier that sees **only a strip of ground, with no target in it**, separates the two classes
perfectly on the official validation videos:

| Input | Official validation, balanced accuracy | Split by filming place |
|---|---|---|
| Ground strip only, visible | **1.000** | 0.467 |
| Ground strip only, thermal | **1.000** | 0.558 |
| Target crop, both cameras | 0.911 | 0.712 |

So a high score on the official split does not show that a model recognises drones. Here the 12 filming places are divided into four groups and every
test place is unseen in training (`scenes.py`, `folds.json`). Training also moves targets into other scenes (`data.py`).

## 2. Results
Score: the top box is on the target **and** has the right class, averaged over videos and then over the two classes. Four place-disjoint folds. The whole experiment
was trained twice: run A (GPU, whole frames; the planned experiment) and run B (CPU, crops around the target; a replication). Each cell: A / B.

| Condition | Visible only | Thermal only | Plain fusion, trained with faults (`concat`) | Attention fusion (`any`) | Attention fusion + hand-over (`sw_top`) |
|---|---|---|---|---|---|
| Both cameras fine | 0.743 / 0.718 | 0.715 / 0.685 | **0.769** / 0.754 | 0.743 / 0.738 | 0.762 / **0.758** |
| Visible broken (9 faults) | 0.275 / 0.291 | **0.715** / 0.685 | 0.705 / **0.710** | 0.713 / 0.691 | 0.710 / 0.689 |
| Thermal broken (9 faults) | **0.743** / **0.718** | 0.313 / 0.324 | 0.699 / 0.710 | 0.671 / 0.677 | 0.727 / 0.715 |
| Mean of the 18 faults | 0.509 / 0.505 | 0.514 / 0.504 | 0.702 / **0.710** | 0.692 / 0.684 | **0.719** / 0.702 |

**Confirmed in both runs**
- A single camera collapses when it breaks; fusion does not. Over the 18 faults plain fusion leads the visible camera by +0.193 / +0.206 and the thermal camera
  by +0.188 / +0.206, with every 95% interval above zero. This includes three fault types never shown in training.
- **The simple method is enough.** Plain fusion trained with faults is at least as good as the attention model that had been planned as the main method.
  What makes fusion robust here is seeing broken sensors in training, not a more complex network.

**Not confirmed, or failed**
- With both cameras fine, no fusion model is reliably better than the best single camera: +0.026 (interval -0.057 to 0.082) and +0.036 (-0.033 to 0.084). There are too few filming places to tell.
- The attention model loses too much when the thermal camera breaks. *Hand-over* was added after seeing this in run A: when the model's own health estimate says that only
  one camera works, the model trained on that camera alone decides (`switch.py`). In run A it gained +0.057 (0.014 to 0.112). Its test on run B was fixed beforehand:
  the gain was +0.039 (**-0.001** to 0.071), just short of the criterion, and it did **not** beat plain fusion (0.702 against 0.710).
- Moving training targets into other scenes helped in both runs on clean data (+0.033, +0.064), but the intervals are wide and include zero.

## 3. "Drone", "bird" or "not sure"
The confidence threshold is set on videos from other places so that at most 10% of the answers are given and wrong (conformal risk control), separately for each
combination of cameras the system itself believes to be healthy. Each cell: share answered / share answered wrongly, run A.

| | Visible only | Plain fusion | Attention fusion | + hand-over |
|---|---|---|---|---|
| Both fine | 0.63 / 0.096 | 0.64 / 0.110 | 0.61 / 0.113 | 0.63 / 0.112 |
| Visible frozen | 0.66 / **0.396** | 0.41 / 0.086 | 0.48 / 0.103 | 0.47 / 0.094 |
| Thermal noise | 0.63 / 0.096 | 0.52 / 0.110 | 0.45 / 0.090 | 0.61 / 0.100 |
| Worst of 19 conditions, wrong (A / B) | 0.396 / 0.285 | 0.135 / 0.127 | 0.113 / 0.124 | **0.113 / 0.110** |

The promise of 0.10 is kept approximately, not exactly. Test places differ from calibration places, so the guarantee is not strict. Knowing which camera is
healthy does help here: hand-over stays closest to the promise in both runs. A single frozen camera breaks it completely, because a frozen image still looks normal to the model.

## Limits
12 filming places, only 5 with drones, so the intervals are wide. Two training runs, one seed each. Short training (about 1,000 steps; in run A
1,700 for the single-camera models, equal time). Faults are synthetic. The health estimate misses many frozen images (44-94% of frozen thermal frames are called healthy).
Even with places separated, a thermal image with the target erased still gives 0.772, so some shortcut remains.

## Run
```bash
pip install torch timm opencv-python-headless numpy scipy pytest
python -m pytest test_avid.py
bash run_kaggle.sh DATA RUNS 12          # downloads the frames, trains 5 models x 4 folds; about 2.6 h on two T4 GPUs
python switch.py RUNS OUT                # hand-over + table by fault group
python compare.py RUNS OUT               # differences with intervals
python evaluate.py OUT                   # every condition, three-way decision
# run B: python train.py --minutes 95 --crop 160 --bs 32 --step 1 --test_step 4 ... on a CPU
```
