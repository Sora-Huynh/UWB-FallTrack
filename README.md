# UWB-FallTrack: Three-Layer Fall Detection from Ultra-Wideband Radar

Our solution to the [ABC Challenge 2027, UWB FallTrack](https://sites.google.com/view/abc2027-uwbfalltrack-challenge/the-challenge#h.qs9yvo6sbnah) task: detect every fall in continuous, unsegmented streams from three UWB radars and predict its start and end time.

📄 **Paper:** *coming soon* · 📦 **Dataset:** [challenge dataset](https://drive.google.com/drive/folders/1vw3cdnXMdV1sPgLtaf5lIwPpzjyIiVzT)

## Method

1. **Proposals:** a LightGBM classifier gives a fall probability for every frame from 142 handcrafted radar features; thresholding gives candidate intervals.
2. **Verification:** an ensemble of three 1-D CNNs checks a 10 s window around each candidate and drops false alarms.
3. **Boundaries:** two LightGBM regressors refine the start and end of each kept event.

## Results

Validation set (5 streams, 67 falls), official evaluator, event F1 at tIoU 0.1 / 0.3 / 0.5:

| Model | F1 mean | F1 @0.1 | F1 @0.3 | F1 @0.5 |
|---|---|---|---|---|
| Layer 1 only | 0.860 | 0.931 | 0.916 | 0.733 |
| **Three layers** | **0.877** | **0.954** | 0.892 | **0.785** |

## Quick start

```bash
pip install -r requirements.txt
pip install torch
pip install -e data/raw/abc2027_uwb_train_v1   # official evaluator, from the challenge package
pip install -e .
```

Download the data from the [challenge dataset folder](https://drive.google.com/drive/folders/1vw3cdnXMdV1sPgLtaf5lIwPpzjyIiVzT) into `data/raw/` (not included, CC BY-NC 4.0).

```bash
python scripts/4_predict.py                  # rebuild the submission from the saved checkpoints (~1 min, CPU)
python scripts/1_preprocess.py               # full pipeline: preprocess,
python scripts/2_train.py [--refit]          #   train,
python scripts/3_validate.py                 #   and score on the validation streams
```

## Citation

If you use this code, please cite our paper. The BibTeX entry will be added here once the paper is published.

Please also cite the dataset papers listed in `data/raw/abc2027_uwb_train_v1/README.md`.
