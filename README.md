# BVRB-Manipuri: code, metadata and results (anonymised for review)

- `data/BVRB-Manipuri-v2/metadata.csv`: one row per image (ID, class, fold, similarity group, source, release status); `data/DATASET_CARD.md` describes the data.
- `notebooks/`: experiments 00-09 (`bvrb_lib.py` holds the shared code). They run on Colab or Kaggle.
- `analysis/fusion.py`: three-view screening, seed-ensemble control and bootstrap tests.
- `analysis/strict.py`, `analysis/ood_baselines.py`, `analysis/fusion_rules.py`: strict replication, out-of-distribution baselines, other fusion rules.
- `kaggle/logs/`: saved model predictions and DINOv2 features that these scripts read.
- `results/`: the tables behind every number in the paper.

`data/photos_own/` holds the 188 dated phone photographs taken by the team (shared with the permission of the owners of the items; non-commercial research use). The other 1,468 images were collected online or lack capture evidence. They are not redistributed here and are available on request.

## Reproduce the results with one command (no images, no GPU, about 10 minutes)

```
pip install -r requirements.txt
python reproduce.py
```

It recomputes the main numbers from the saved model predictions, compares each with the value in the paper and prints `ALL CHECKS PASSED`.

## Where each claim comes from

| Claim in the paper | Training notebook | Saved predictions (`kaggle/logs/`) | Check |
|---|---|---|---|
| Six models, five folds (Table II) | `01_train_cross_validation` | `bvrb-02a-results` | `reproduce.py` |
| Extra seeds | `01` with other seeds | `bvrb-01d-seeds` | `analysis/fusion.py` |
| Rejection rules (Table III) | `08_hybrid_gate` (features) | `bvrb-08-hybrid-gate` | `analysis/ood_baselines.py` |
| Three-view screening (Table IV) | `05_textile_focused_training` | `bvrb-05-textile` | `analysis/fusion.py`, `fusion_rules.py` |
| Strict replication, fixed 20th epoch (Table V) | `09_strict_replication` (`cfg.extra["select"] = "last"`) | `bvrb-09a-strict`, `bvrb-09b-strict` | `analysis/strict.py` |
| New places, 188 dated photographs | `07_session_disjoint`, `09` | `bvrb-07-session-disjoint`, `bvrb-09a/b-strict` | `reproduce.py` |
| ReAct and ASH-S (Table III) | `11_react_ash` | `bvrb-11-react-ash` | `analysis/react_ash.py` |
| Binary baseline | `10_binary_baseline` | `bvrb-10-binary` | `analysis/binary.py` |
| Training with look-alikes | `01` (protocol B) | `bvrb-01c-protocol-b` | `reproduce.py`, `analysis/imitation_ab.py` |
| Why look-alikes are accepted | none | `bvrb-08-hybrid-gate` | `analysis/similarity.py` (needs the annotators' sheets); values in `results/similarity.csv` |

## Training again

The notebooks `00` to `11` run on Colab or Kaggle with a T4 GPU (`requirements-training.txt`). They need all 1,656 images, 1,468 of which are only
available on request, so retraining is not possible from this repository alone. GPU training is not bit-for-bit deterministic.
