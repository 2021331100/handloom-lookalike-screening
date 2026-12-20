# BVRB-Manipuri: code, metadata and results (anonymised for review)

- `data/BVRB-Manipuri-v2/metadata.csv`: one row per image (ID, class, fold, similarity group, source, release status); `data/DATASET_CARD.md` describes the data.
- `notebooks/`: experiments 00-09 (`bvrb_lib.py` holds the shared code). They run on Colab or Kaggle.
- `analysis/fusion.py`: three-view screening, seed-ensemble control and bootstrap tests.
- `analysis/strict.py`, `analysis/ood_baselines.py`, `analysis/fusion_rules.py`: strict replication, out-of-distribution baselines, other fusion rules.
- `kaggle/logs/`: saved model predictions and DINOv2 features that these scripts read.
- `results/`: the tables behind every number in the paper.

Images are not in this repository. Own photographs and, on request, the online images will be released after review.

## Reproduce the main tables without images or a GPU

```
pip install numpy pandas scipy scikit-learn torch pillow
python analysis/fusion.py
python analysis/strict.py
python analysis/ood_baselines.py
python analysis/fusion_rules.py
```
