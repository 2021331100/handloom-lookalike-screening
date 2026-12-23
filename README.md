# BVRB-Manipuri: code, metadata and results (anonymised for review)

- `data/BVRB-Manipuri-v2/metadata.csv`: one row per image (ID, class, fold, similarity group, source, release status); `data/DATASET_CARD.md` describes the data.
- `notebooks/`: experiments 00-09 (`bvrb_lib.py` holds the shared code). They run on Colab or Kaggle.
- `analysis/fusion.py`: three-view and three-seed ensembles and bootstrap tests.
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

Acceptance in the paper means: the predicted class is Manipuri **and** the score passes a threshold set on genuine validation images.

| Claim in the paper | Training notebook | Saved predictions (`kaggle/logs/`) | Check |
|---|---|---|---|
| Models, most probable class and energy (Table II) | `01_train_cross_validation`, `10_binary_baseline` | `bvrb-02a-results`, `bvrb-01d-seeds`, `bvrb-10-binary` | `reproduce.py`, `analysis/energy_models.py` |
| Rejection rules (Table III) | `05`, `11_react_ash`, `12_features_control` | `bvrb-05-textile`, `bvrb-11-react-ash`, `bvrb-12-features-control` | `analysis/final_checks.py` (FPR95, AUROC, ensembles, intervals), `analysis/fair_ood.py` |
| Strict folds (Table IV) | `09_strict_replication` (20th epoch, `cfg.extra["select"] = "last"`) | `bvrb-09a-strict`, `bvrb-09b-strict` | `analysis/final_checks.py`, `analysis/fair_strict.py`, `analysis/strict.py` |
| New places, 188 dated photographs | `07_session_disjoint`, `09`, `12` | `bvrb-07-session-disjoint`, `bvrb-09a/b-strict` | `reproduce.py`, `analysis/fair_strict.py` |
| Training with look-alikes | `01` (protocol B) | `bvrb-01c-protocol-b` | `reproduce.py` |
| Why look-alikes are accepted | none | `bvrb-08-hybrid-gate` | values in `results/similarity.csv` |

`analysis/ood_baselines.py` and `react_ash.py` threshold the raw scores without the class condition. They are kept for the record and are not used in the paper.

## Training again

The notebooks `00` to `13` run on Colab or Kaggle with a T4 GPU (`requirements-training.txt`). They need all 1,656 images, 1,468 of which are only
available on request, so retraining is not possible from this repository alone. GPU training is not bit-for-bit deterministic.
