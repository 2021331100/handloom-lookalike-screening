"""Generates the experiment notebooks (run: python build_notebooks.py). Edit cells here, not in the .ipynb."""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell as md, new_code_cell as code

SETUP = r'''# ---- Environment setup (same in every notebook) ----
import os, sys, subprocess
SMOKE = os.environ.get("BVRB_SMOKE") == "1"          # local CPU smoke test; leave unset on Colab
IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = os.path.exists("/kaggle/input") and not IN_COLAB

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    # >>> EDIT if you put the kit somewhere else in your Drive <<<
    KIT = "/content/drive/MyDrive/BVRB_paper_kit"
    subprocess.run("pip -q install timm==1.0.15 grad-cam==1.5.4 rembg==2.0.62 onnxruntime-gpu statsmodels", shell=True)
    DATA_ZIP = f"{KIT}/data/BVRB-Manipuri-v2.zip"
    DATA_ROOT = "/content/BVRB-Manipuri-v2"
    if not os.path.exists(f"{DATA_ROOT}/metadata.csv"):          # unzip to fast local disk once per session
        PARTS = f"{KIT}/data/zip_parts"                            # the zip may be stored in ~6.5 MB parts
        if not os.path.exists(DATA_ZIP) and os.path.isdir(PARTS):
            import glob, hashlib
            parts = sorted(glob.glob(f"{PARTS}/BVRB-Manipuri-v2.zip.part*"))
            with open("/content/BVRB-Manipuri-v2.zip", "wb") as w:
                for p in parts:
                    w.write(open(p, "rb").read())
            want = open(f"{PARTS}/SHA256.txt").read().split()[0]
            got = hashlib.sha256(open("/content/BVRB-Manipuri-v2.zip", "rb").read()).hexdigest()
            assert got == want, f"zip parts incomplete or corrupted ({len(parts)} parts found); re-check data/zip_parts"
            DATA_ZIP = "/content/BVRB-Manipuri-v2.zip"
            print(f"joined {len(parts)} parts, checksum OK")
        subprocess.run(f'unzip -q -o "{DATA_ZIP}" -d /content', shell=True, check=True)
    OUT_DIR = f"{KIT}/results"                                     # results persist in Drive
elif IN_KAGGLE:
    # Kaggle: data + code come from attached Kaggle Datasets; earlier steps' results from attached notebook outputs
    import glob, shutil
    subprocess.run("pip -q install timm==1.0.15 grad-cam==1.5.4 rembg==2.0.62 onnxruntime-gpu statsmodels", shell=True)
    def _find(pattern):
        hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True), key=len)
        return hits[0] if hits else None
    meta = _find("BVRB-Manipuri-v2/metadata.csv") or _find("metadata.csv")
    if meta and os.path.exists(os.path.join(os.path.dirname(meta), "images")):
        DATA_ROOT = os.path.dirname(meta)                          # Kaggle already unpacked the zip
    else:
        DATA_ZIP = _find("BVRB-Manipuri-v2.zip"); assert DATA_ZIP, "attach the bvrb-manipuri-v2 dataset"
        DATA_ROOT = "/kaggle/tmp/BVRB-Manipuri-v2"
        if not os.path.exists(f"{DATA_ROOT}/metadata.csv"):
            subprocess.run(f'unzip -q -o "{DATA_ZIP}" -d /kaggle/tmp', shell=True, check=True)
    LIB = _find("bvrb_lib.py"); assert LIB, "attach the bvrb-kit-code dataset"
    KIT = os.path.dirname(LIB)
    OUT_DIR = "/kaggle/working/results"
    for src in sorted(glob.glob("/kaggle/input/**/results/", recursive=True)):  # carry earlier results forward
        src = src.rstrip("/")
        if os.path.basename(os.path.dirname(src)) != "results":
            shutil.copytree(src, OUT_DIR, dirs_exist_ok=True); print("carried over results from", src)
else:
    KIT = os.environ.get("BVRB_KIT", os.path.abspath(".."))
    DATA_ROOT = os.environ.get("BVRB_DATA", f"{KIT}/data/BVRB-Manipuri-v2")
    OUT_DIR = os.environ.get("BVRB_OUT", f"{KIT}/results{'_smoke' if SMOKE else ''}")

sys.path.insert(0, KIT if IN_KAGGLE else f"{KIT}/notebooks")
import importlib, bvrb_lib as B
importlib.reload(B)
cfg = B.CFG(data_root=DATA_ROOT, out_dir=OUT_DIR)
if SMOKE:   # tiny, fast settings that only check the code path
    cfg.epochs, cfg.batch_size, cfg.num_workers, cfg.folds, cfg.max_train_images = 1, 8, 0, (0,), 48
os.makedirs(OUT_DIR, exist_ok=True)
B.seed_everything(cfg.seed)
df = B.load_metadata(cfg)
print("device:", B.device(), "| images:", len(df), "| out:", OUT_DIR, "| smoke:", SMOKE)
'''


def nb(cells, name):
    n = new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
    nbf.write(n, name)
    print("wrote", name)


# ============================================================================ 00 data check
nb([
    md("""# 00 · Data check and dataset figures (BVRB-Manipuri v2)
Run this first. It verifies the dataset package, re-checks for duplicates by hash, and produces the
dataset tables and figures for the paper (class/fold table, class × source table, sample grid,
Manipuri vs imitation figure).

**Inputs:** `BVRB_paper_kit/data/BVRB-Manipuri-v2.zip` in your Google Drive (contains `metadata.csv` and `images/`).
**Runtime:** CPU is enough (≈2 min)."""),
    code(SETUP),
    md("## 1. Integrity and duplicate check (exact hash + perceptual hash)"),
    code(r'''import hashlib, numpy as np, pandas as pd
from PIL import Image
import imagehash if False else None
'''.replace("import imagehash if False else None\n", "") + r'''# exact duplicates: SHA-256 of decoded pixels
def pix_hash(p):
    return hashlib.sha256(B.load_rgb(p, 256).tobytes()).hexdigest()
df["pix"] = [pix_hash(p) for p in df["path"]]
dup = df[df.duplicated("pix", keep=False)].sort_values("pix")
print("exact pixel duplicates:", len(dup))
display(dup[["image_id", "label", "original_filename"]]) if len(dup) else None

# file hashes listed in metadata must match the files
bad = [r.image_id for r in df.itertuples() if hashlib.sha256(open(r.path, "rb").read()).hexdigest() != r.sha256]
print("sha256 mismatches:", len(bad))
assert len(bad) == 0 and len(dup) == 0, "fix duplicates/corruption before training"'''),
    md("## 2. Dataset tables (for the paper)"),
    code(r'''lab = df[df.label != B.HARD_NEG]
tab = pd.crosstab(lab.label, lab.fold, margins=True, margins_name="Total").reindex(B.CLASSES + ["Total"])
tab.columns = [f"fold {c}" if c != "Total" else c for c in tab.columns]
print("Images per class and fold (each fold is the test set once):"); display(tab)
print("Hard negatives (test-only):", (df.label == B.HARD_NEG).sum(), "| visual-similarity groups:", df.group_id.nunique())
src = pd.crosstab(df.label, df.location if (df.location.fillna("").astype(str) != "").any() else df.source_type, margins=True).reindex(B.CLASSES + [B.HARD_NEG, "All"])
print("\nClass × source (shortcut risk: a class dominated by one source can be recognised by source):"); display(src)
os.makedirs(f"{OUT_DIR}/tables", exist_ok=True)
tab.to_csv(f"{OUT_DIR}/tables/class_by_fold.csv"); src.to_csv(f"{OUT_DIR}/tables/class_by_source.csv")
with open(f"{OUT_DIR}/tables/class_by_fold.tex", "w") as f: f.write(tab.to_latex())'''),
    md("## 3. Figure: sample images per class"),
    code(r'''import matplotlib.pyplot as plt
rng = np.random.default_rng(cfg.seed)
cols = 6
rows_ = B.CLASSES + [B.HARD_NEG]
fig, ax = plt.subplots(len(rows_), cols, figsize=(cols * 1.6, len(rows_) * 1.7))
for i, c in enumerate(rows_):
    sub = df[df.label == c]
    pick = sub.sample(min(cols, len(sub)), random_state=cfg.seed)
    for j in range(cols):
        a = ax[i, j]; a.axis("off")
        if j < len(pick):
            a.imshow(B.load_rgb(pick.iloc[j].path, 300))
    ax[i, 0].text(-0.08, 0.5, c.replace("_", "\n"), transform=ax[i, 0].transAxes, ha="right", va="center", fontsize=8)
plt.tight_layout(); os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)
plt.savefig(f"{OUT_DIR}/figures/fig_samples_per_class.pdf", bbox_inches="tight", dpi=200); plt.show()'''),
    md("## 4. Figure: documented Manipuri items next to visually similar imitations (hard negatives)"),
    code(r'''hn = df[df.label == B.HARD_NEG].sample(min(5, (df.label == B.HARD_NEG).sum()), random_state=1)
real = df[df.is_manipuri == 1].sample(5, random_state=1)
if len(hn):
    fig, ax = plt.subplots(2, 5, figsize=(10, 4.4))
    for j in range(5):
        for i, part in enumerate((real, hn)):
            ax[i, j].axis("off")
            if j < len(part):
                ax[i, j].imshow(B.load_rgb(part.iloc[j].path, 300)); ax[i, j].set_title(part.iloc[j].label.replace("_", " "), fontsize=7)
    ax[0, 0].text(-0.1, .5, "Manipuri", transform=ax[0, 0].transAxes, ha="right", va="center")
    ax[1, 0].text(-0.1, .5, "Imitation", transform=ax[1, 0].transAxes, ha="right", va="center")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/figures/fig_real_vs_imitation.pdf", bbox_inches="tight", dpi=200); plt.show()'''),
], "00_data_check_and_figures.ipynb")

# ============================================================================ 01 training
nb([
    md("""# 01 · Five-fold cross-validation training
Trains every model on the 5 grouped folds and saves, per fold, the validation/test/hard-negative logits
and the checkpoint to `results/protocol{A|B}/<model>/`. **Resumable:** if Colab disconnects, run the
notebook again and finished folds are skipped.

* **Protocol A (main result):** hard negatives are never trained on; every fold model scores them.
* **Protocol B (ablation):** hard negatives are added to *Non_Manipuri* for training (grouped folds), and only
  unseen imitations are scored. Run it for the best model only.

**Runtime:** Colab GPU (T4 is fine). Approx. per model for 5 folds × 20 epochs: ResNet-50 / EfficientNet-B0
≈ 30–40 min, ConvNeXt-S / ViT-B ≈ 60–80 min, DINOv2 probe ≈ 15 min. Use Colab Pro or run models across
several sessions; progress is saved after every fold."""),
    code(SETUP),
    md("## Settings"),
    code(r'''MODELS_TO_RUN = ["convnext_small", "vit_base", "resnet50", "efficientnet_b0", "dinov2_probe", "cnn_scratch"]
PROTOCOL = "A"           # "A" main experiment; "B" = train with hard negatives (run for best model only)
cfg.protocol = PROTOCOL
cfg.epochs = cfg.epochs if not SMOKE else 1
SEEDS = [42]             # for the seed-variance check use e.g. [42, 7, 2024] with the best model only
if SMOKE:
    MODELS_TO_RUN = ["smoke_tiny", "cnn_scratch"]
print(cfg)'''),
    md("## Run cross-validation"),
    code(r'''import time
log_file = open(f"{OUT_DIR}/train_log.txt", "a")
def log(msg):
    print(msg); log_file.write(msg + "\n"); log_file.flush()
base_out = cfg.out_dir
for seed in SEEDS:
    cfg.seed = seed
    cfg.out_dir = base_out if seed == 42 else f"{base_out}/seed{seed}"
    for name in MODELS_TO_RUN:
        t0 = time.time()
        out = B.run_cv(name, df, cfg, log=log, save_ckpt=not SMOKE or name == "smoke_tiny")
        log(f"== {name} seed {seed} done in {(time.time() - t0) / 60:.1f} min -> {out}")
cfg.out_dir = base_out'''),
    md("""## Protocol B: train the best model with the imitations (run after notebook 02)
Notebook 02 writes `tables/best_model.json`. Then set `RUN_PROTOCOL_B = True` and run this cell. The
imitations are added to Non_Manipuri for training (5 group folds, `hn_fold`), and each imitation is
scored only by the fold model that never saw it. Re-run notebook 02 afterwards: its hard-negative
table then shows protocol A and protocol B side by side."""),
    code(r'''import json, os, time
if "log" not in globals(): log = print
RUN_PROTOCOL_B = SMOKE          # set True on Colab after notebook 02 has chosen the best model
if RUN_PROTOCOL_B:
    bm = f"{OUT_DIR}/tables/best_model.json"
    best = json.load(open(bm))["best_model"] if os.path.exists(bm) else ("smoke_tiny" if SMOKE else "convnext_small")
    cfg.protocol, cfg.seed = "B", 42
    t0 = time.time()
    out = B.run_cv(best, df, cfg, log=log, save_ckpt=False)
    log(f"== protocol B {best} done in {(time.time() - t0) / 60:.1f} min -> {out}")
    cfg.protocol = PROTOCOL'''),
    md("## Learning curves (one panel per model, all folds)"),
    code(r'''import glob, pandas as pd, matplotlib.pyplot as plt
models = [m for m in MODELS_TO_RUN if glob.glob(f"{OUT_DIR}/protocol{PROTOCOL}/{m}/history_fold*.csv")]
if not models: print("no protocol-A models trained in this run; learning curves skipped")
else:
    fig, ax = plt.subplots(1, len(models), figsize=(4 * len(models), 3), squeeze=False)
    for a, m in zip(ax[0], models):
        for f in sorted(glob.glob(f"{OUT_DIR}/protocol{PROTOCOL}/{m}/history_fold*.csv")):
            h = pd.read_csv(f); k = f[-5]
            a.plot(h.epoch, h.train_loss, "-", alpha=.7, label=f"train f{k}"); a.plot(h.epoch, h.val_loss, "--", alpha=.7, label=f"val f{k}")
        a.set_title(m); a.set_xlabel("epoch"); a.set_ylabel("loss")
    ax[0][0].legend(fontsize=6); plt.tight_layout()
    os.makedirs(f"{OUT_DIR}/figures", exist_ok=True); plt.savefig(f"{OUT_DIR}/figures/fig_learning_curves_{PROTOCOL}.pdf"); plt.show()'''),
], "01_train_cross_validation.ipynb")

# ============================================================================ 02 results
nb([
    md("""# 02 · Results, statistics, calibration and hard-negative screening
Reads the saved fold logits (no training) and produces every number for the Results section:

1. per-model **mean ± std over 5 folds** (accuracy, balanced accuracy, macro-F1, …) and pooled out-of-fold results with Wilson CIs;
2. **McNemar** tests between the best model and the others (paired, out-of-fold);
3. **calibration:** NLL, ECE, Brier, reliability diagram, before/after **temperature scaling** (fitted on each fold's validation set);
4. confusion matrix and per-class table of the best model;
5. **hard-negative false-accept rate** (imitations predicted as Manipuri), protocol A vs B, plus open-set AUROC;
6. error rate **by source** (online / own photo, and by confirmed location).

**Runtime:** CPU is enough."""),
    code(SETUP),
    code(r'''import numpy as np, pandas as pd, matplotlib.pyplot as plt, itertools, json, glob
from sklearn.metrics import confusion_matrix, roc_auc_score, precision_recall_fscore_support
from statsmodels.stats.contingency_tables import mcnemar
PROTOCOL = "A"
MODELS = ["convnext_small", "vit_base", "resnet50", "efficientnet_b0", "dinov2_probe", "cnn_scratch"]
if SMOKE: MODELS = ["smoke_tiny", "cnn_scratch"]
# textile-focused variants trained in notebook 05 ("<backbone>+srcaug", "+fgonly", "+patch") are added automatically
MODELS += sorted(os.path.basename(p) for p in glob.glob(f"{OUT_DIR}/protocol{PROTOCOL}/*+*") if glob.glob(f"{p}/fold*.npz"))
res = {m: B.load_cv(OUT_DIR, PROTOCOL, m) for m in MODELS}
res = {m: r for m, r in res.items() if r}
print({m: len(r) for m, r in res.items()}, "folds loaded")
os.makedirs(f"{OUT_DIR}/tables", exist_ok=True); os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)'''),
    md("## 1. Per-fold mean ± std and pooled out-of-fold metrics"),
    code(r'''rows, pooled, oof = [], [], {}
for m, folds in res.items():
    per = []
    for d in folds:
        T = B.fit_temperature(d["val_logits"], d["val_y"])
        mt = B.classification_metrics(d["test_logits"], d["test_y"]); mt.update(model=m, fold=d["fold"], T=T)
        mc = B.classification_metrics(d["test_logits"], d["test_y"], T)
        mt.update(nll_ts=mc["nll"], ece_ts=mc["ece"]); per.append(mt)
    rows += per
    L = np.concatenate([d["test_logits"] for d in folds]); Y = np.concatenate([d["test_y"] for d in folds])
    ids = np.concatenate([d["test_ids"] for d in folds])
    oof[m] = pd.DataFrame({"image_id": ids, "y": Y, "pred": L.argmax(1)}).set_index("image_id")
    pm = B.classification_metrics(L, Y); lo, hi = B.wilson(int((L.argmax(1) == Y).sum()), len(Y))
    pm.update(model=m, acc_ci_low=lo, acc_ci_high=hi); pooled.append(pm)
per_fold = pd.DataFrame(rows)
keys = ["accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall", "nll", "nll_ts", "ece", "ece_ts", "brier"]
summary = per_fold.groupby("model")[keys].agg(["mean", "std"])
fmt = pd.DataFrame({k: summary[k]["mean"].map("{:.4f}".format) + " ± " + summary[k]["std"].map("{:.4f}".format) for k in keys})
fmt = fmt.loc[sorted(fmt.index, key=lambda m: -summary.loc[m, ("macro_f1", "mean")])]
display(fmt); pooled = pd.DataFrame(pooled).set_index("model"); display(pooled)
per_fold.to_csv(f"{OUT_DIR}/tables/per_fold_metrics_{PROTOCOL}.csv", index=False)
fmt.to_csv(f"{OUT_DIR}/tables/main_results_mean_std_{PROTOCOL}.csv"); pooled.to_csv(f"{OUT_DIR}/tables/pooled_oof_{PROTOCOL}.csv")
with open(f"{OUT_DIR}/tables/main_results_{PROTOCOL}.tex", "w") as f: f.write(fmt[["accuracy", "balanced_accuracy", "macro_f1", "nll_ts", "ece_ts"]].to_latex())
BEST = [m for m in fmt.index if "+" not in m][0]     # best plain backbone; variants are compared against it
print("best backbone by mean macro-F1:", BEST)'''),
    md("## 2. McNemar tests (best model vs each other model, same out-of-fold images)"),
    code(r'''mc_rows = []
for m in res:
    if m == BEST: continue
    a = oof[BEST]; b = oof[m].reindex(a.index)
    ca, cb = (a.pred == a.y).values, (b.pred == b.y).values
    tbl = [[int((ca & cb).sum()), int((ca & ~cb).sum())], [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
    r = mcnemar(tbl, exact=True)
    mc_rows.append(dict(best=BEST, other=m, best_only_correct=tbl[0][1], other_only_correct=tbl[1][0], p_value=r.pvalue))
mc = pd.DataFrame(mc_rows)
if len(mc):
    from statsmodels.stats.multitest import multipletests
    mc["p_holm"] = multipletests(mc.p_value, method="holm")[1]
display(mc); mc.to_csv(f"{OUT_DIR}/tables/mcnemar_{PROTOCOL}.csv", index=False)'''),
    md("## 3. Calibration: reliability diagram of the best model (pooled OOF, before/after temperature scaling)"),
    code(r'''def reliability(ax, probs, y, title, n_bins=10):
    conf, acc = probs.max(1), (probs.argmax(1) == y)
    bins = np.linspace(0, 1, n_bins + 1); xs, ys, ns = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        msk = (conf > lo) & (conf <= hi)
        if msk.any(): xs.append(conf[msk].mean()); ys.append(acc[msk].mean()); ns.append(msk.sum())
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.bar(xs, ys, width=0.08, alpha=.7, edgecolor="k")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title(f"{title}\nECE={B.ece_score(probs, y):.3f}")
folds = res[BEST]
P0 = np.concatenate([B.softmax(d["test_logits"]) for d in folds]); Y = np.concatenate([d["test_y"] for d in folds])
P1 = np.concatenate([B.softmax(d["test_logits"], B.fit_temperature(d["val_logits"], d["val_y"])) for d in folds])
fig, ax = plt.subplots(1, 2, figsize=(7, 3.2)); reliability(ax[0], P0, Y, f"{BEST} uncalibrated"); reliability(ax[1], P1, Y, "temperature scaled")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/figures/fig_reliability_{BEST}.pdf"); plt.show()'''),
    md("## 4. Confusion matrix and per-class results of the best model (pooled OOF)"),
    code(r'''import seaborn as sns
pred = P1.argmax(1); cm = confusion_matrix(Y, pred, labels=range(len(B.CLASSES)))
plt.figure(figsize=(6.5, 5.5)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=B.CLASSES, yticklabels=B.CLASSES, cbar=False)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.xticks(rotation=45, ha="right"); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/fig_confusion_{BEST}.pdf"); plt.show()
p, r, f, s = precision_recall_fscore_support(Y, pred, labels=range(len(B.CLASSES)), average=None, zero_division=0)
pc = pd.DataFrame(dict(precision=p, recall=r, f1=f, support=s), index=B.CLASSES)
pc["recall_95CI"] = [f"[{B.wilson(int(round(rr * ss)), ss)[0]:.2f}, {B.wilson(int(round(rr * ss)), ss)[1]:.2f}]" for rr, ss in zip(r, s)]
display(pc.round(4)); pc.to_csv(f"{OUT_DIR}/tables/per_class_{BEST}.csv")'''),
    md("""## 5. Hard-negative screening
*False accept* = an imitation predicted as any Manipuri category. In protocol A each imitation is scored by all
5 fold models (probabilities averaged); in protocol B only by the fold model that did not train on it.
Open-set AUROC: how well `1 − p(Non_Manipuri)` separates real Manipuri test images from imitations.

**Same-source AUROC.** All imitations are online images, while some real Manipuri images are own photos. The
column `AUROC_same_source` therefore compares imitations only with real Manipuri images that are *also online*.
If it is close to the overall AUROC, the capture source did not drive the result; a large drop means it did."""),
    code(r'''def hn_report(protocol, model):
    r, dec = B.imitation_report(B.load_cv(OUT_DIR, protocol, model), df)
    return (dict(protocol=protocol, model=model, **r), dec) if r else None
out_rows = []
for proto in ("A", "B"):
    for m in (res if proto == "A" else [BEST]):
        r = hn_report(proto, m)
        if r: out_rows.append(r[0]); r[1].to_csv(f"{OUT_DIR}/tables/hardneg_predictions_{proto}_{m}.csv")
hnr = pd.DataFrame(out_rows); display(hnr); hnr.to_csv(f"{OUT_DIR}/tables/hard_negative_screening.csv", index=False)'''),
    md("## 6. Error rate by source (online vs own photo, and by location)"),
    code(r'''o = oof[BEST].join(df.set_index("image_id")[["origin", "label", "location"]])
o["error"] = (o.pred != o.y).astype(int)
by_src = o.groupby("origin").error.agg(["count", "sum", "mean"]).rename(columns={"sum": "errors", "mean": "error_rate"})
display(by_src.round(4)); by_src.to_csv(f"{OUT_DIR}/tables/errors_by_source_{BEST}.csv")
if o.location.notna().any() and (o.location.astype(str).str.len() > 0).any():
    display(o.groupby("location").error.agg(["count", "sum", "mean"]))'''),
    code(r'''json.dump({"best_model": BEST, "protocol": PROTOCOL}, open(f"{OUT_DIR}/tables/best_model.json", "w"))
print("All tables in", f"{OUT_DIR}/tables", "and figures in", f"{OUT_DIR}/figures")'''),
], "02_results_statistics_calibration.ipynb")

# ============================================================================ 03 shortcut analysis
nb([
    md("""# 03 · Shortcut analysis: is the model looking at the textile or at the background?
Uses the trained fold checkpoints of the best model (from notebook 01) and the out-of-fold test images.

| Test | What it shows | Shortcut if… |
|---|---|---|
| **A. Background removed** (foreground kept, background → grey) | accuracy without background cues | accuracy drops a lot |
| **B. Background only** (textile masked out) | accuracy from background alone | accuracy far above chance (12.5 %) |
| **C. Central textile patch** (centre 50 % crop) | accuracy from fabric texture/motif only | — (should stay high) |
| **D. Grad-CAM** + share of attention inside the textile mask | where the model looks | most attention outside the mask |
| **E. Source-only probe** (frozen DINOv2 features → source label) | whether capture source is easy to predict | source is predictable *and* correlated with class |
| **F. Cross-source test** (train online-only, test on own photos (home, market, Komolganj)) | generalisation to a new capture domain | large drop |

**Runtime:** Colab GPU recommended (background removal with `rembg` ≈ 3–5 min on GPU)."""),
    code(SETUP),
    code(r'''import json, glob, numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from PIL import Image
PROTOCOL = "A"
BEST = json.load(open(f"{OUT_DIR}/tables/best_model.json"))["best_model"] if os.path.exists(f"{OUT_DIR}/tables/best_model.json") else ("smoke_tiny" if SMOKE else "convnext_small")
MASK_METHOD = "grabcut" if SMOKE else "rembg"      # rembg (U2-Net) on Colab; OpenCV GrabCut fallback
print("analysing", BEST)
ckpts = sorted(glob.glob(f"{OUT_DIR}/protocol{PROTOCOL}/{BEST}/model_fold*.pt"))
assert ckpts, "run notebook 01 first (checkpoints are needed)"
lab = df[df.label != B.HARD_NEG]'''),
    md("## Foreground masks (computed once, cached)"),
    code(r'''MASK_DIR = f"{OUT_DIR}/masks"; os.makedirs(MASK_DIR, exist_ok=True)
def get_mask(iid, im):      # same cache and same fallback as notebook 05 (<5 % foreground = failed mask -> whole image is textile)
    return B.load_mask(MASK_DIR, iid, im.size)
_te0 = B.split_for_fold(df, 0, cfg)[2]
eval_ids = lab.image_id.tolist() if not SMOKE else pd.concat([g.head(5) for _, g in _te0.groupby(["label", "origin"])]).image_id.tolist()
B.ensure_masks(df[df.image_id.isin(eval_ids)], MASK_DIR, MASK_METHOD)
frac = {i: np.array(Image.open(f"{MASK_DIR}/{i}.png")).mean() / 255 for i in eval_ids}
_f = np.array(list(frac.values()))
print(f"mean foreground fraction: {_f.mean():.2f} | failed masks (<5 %): {(_f < .05).sum()} | almost no background (>95 %): {(_f > .95).sum()}")'''),
    md("## Evaluate fold models on modified test images (tests A, B, C)"),
    code(r'''GREY = (124, 116, 104)
def bg_removed(im, iid):
    mk = get_mask(iid, im); a = np.array(im); a[~mk] = GREY; return Image.fromarray(a)
def bg_only(im, iid):
    mk = get_mask(iid, im); a = np.array(im); a[mk] = GREY; return Image.fromarray(a)
def centre_patch(im, iid):
    w, h = im.size; return im.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4))
VARIANTS = {"original": None, "A_background_removed": bg_removed, "B_background_only": bg_only, "C_centre_patch": centre_patch}
rows, per_img = [], []
for ck in ckpts:
    k = int(ck.split("fold")[-1].split(".")[0])
    te = B.split_for_fold(df, k, cfg)[2]
    te = te[te.image_id.isin(eval_ids)]
    if te.empty: continue
    model = B.build_model(BEST, pretrained=False); model.load_state_dict(torch.load(ck, map_location="cpu"))
    for vname, fn in VARIANTS.items():
        lg, y = B.predict_logits(model, B.make_loader(te, cfg, False, image_fn=fn))
        m = B.classification_metrics(lg, y); m.update(fold=k, variant=vname); rows.append(m)
        per_img.append(pd.DataFrame(dict(image_id=te.image_id.values, fold=k, variant=vname, y=y, pred=lg.argmax(1), mask_fraction=[frac[i] for i in te.image_id])))
sc = pd.DataFrame(rows)
tab = sc.groupby("variant")[["accuracy", "balanced_accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
display(tab); os.makedirs(f"{OUT_DIR}/tables", exist_ok=True); tab.to_csv(f"{OUT_DIR}/tables/shortcut_tests_{BEST}.csv")
pim = pd.concat(per_img); pim["correct"] = pim.y == pim.pred; pim.to_csv(f"{OUT_DIR}/tables/shortcut_per_image_{BEST}.csv", index=False)
ok = pim[pim.mask_fraction.between(.05, .95)]      # images that have both a usable mask and visible background
print("images with usable mask:", ok.image_id.nunique()); display(ok.groupby("variant").correct.mean().round(4))
print("chance level (8 classes, balanced accuracy) = 0.125")'''),
    md("## D. Grad-CAM: examples per class + share of attention on the textile"),
    code(r'''from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
k0 = int(ckpts[0].split("fold")[-1].split(".")[0])
model = B.build_model(BEST, pretrained=False); model.load_state_dict(torch.load(ckpts[0], map_location="cpu")); model.eval()
rt = B.vit_reshape_transform if ("vit" in BEST or "dinov2" in BEST) else None
cam = GradCAM(model=model, target_layers=[B.gradcam_target_layer(model, BEST)], reshape_transform=rt)
te = B.split_for_fold(df, k0, cfg)[2]; te = te[te.image_id.isin(eval_ids)]
tfm = B.build_transforms(cfg.img_size, False)
ratios, examples = [], []
for r in te.itertuples():
    im = B.load_rgb(r.path); x = tfm(im)[None]
    g = cam(input_tensor=x, targets=None)[0]
    mk = np.array(Image.fromarray(get_mask(r.image_id, im).astype(np.uint8) * 255).resize((int(cfg.img_size * 1.143),) * 2))
    off = (mk.shape[0] - cfg.img_size) // 2; mk = mk[off:off + cfg.img_size, off:off + cfg.img_size] > 127
    ratios.append(dict(image_id=r.image_id, label=r.label, cam_on_textile=float(g[mk].sum() / max(g.sum(), 1e-8)), textile_area=float(mk.mean())))
    examples.append((r, x, g))
cr = pd.DataFrame(ratios)
print("Grad-CAM mass on textile (mean):", cr.cam_on_textile.mean().round(3), "| textile area (mean):", cr.textile_area.mean().round(3))
display(cr.groupby("label")[["cam_on_textile", "textile_area"]].mean().round(3)); cr.to_csv(f"{OUT_DIR}/tables/gradcam_textile_share_{BEST}.csv", index=False)
pick = pd.DataFrame([(e[0].label, i) for i, e in enumerate(examples)]).groupby(0).head(2)[1].tolist()[:16]
fig, ax = plt.subplots(2, max(1, (len(pick) + 1) // 2), figsize=(2.2 * max(1, (len(pick) + 1) // 2), 4.6), squeeze=False)
for a in ax.ravel(): a.axis("off")
for a, i in zip(ax.ravel(), pick):
    r, x, g = examples[i]; img = (x[0].permute(1, 2, 0).numpy() * np.array(B.STD) + np.array(B.MEAN)).clip(0, 1)
    a.imshow(show_cam_on_image(img.astype(np.float32), g, use_rgb=True)); a.set_title(r.label.split("_")[0], fontsize=7)
plt.tight_layout(); os.makedirs(f"{OUT_DIR}/figures", exist_ok=True); plt.savefig(f"{OUT_DIR}/figures/fig_gradcam_{BEST}.pdf", dpi=200); plt.show()'''),
    md("## E. Source-only probe and F. cross-source test (frozen DINOv2 features + logistic regression)"),
    code(r'''from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score
import timm
fx = timm.create_model("vit_small_patch14_dinov2.lvd142m" if not SMOKE else "resnet18.a1_in1k", pretrained=True, num_classes=0, **({"img_size": 224} if not SMOKE else {})).to(B.device()).eval()
sub = lab[lab.image_id.isin(eval_ids)].reset_index(drop=True)
feats = []
with torch.no_grad():
    for x, _ in B.make_loader(sub, cfg, False):
        feats.append(fx(x.to(B.device())).float().cpu().numpy())
X = np.concatenate(feats)
known = sub.origin.isin(["online", "own_photo"]).values
out = {}
# how strongly is source tied to class? (Cramer's V on ALL labelled images with a known source; no model needed)
from scipy.stats import chi2_contingency
_k = lab[lab.origin.isin(["online", "own_photo"])]
ct = pd.crosstab(_k.label, _k.origin).values
out["cramers_v_class_source_all_labelled"] = float(np.sqrt(chi2_contingency(ct)[0] / (ct.sum() * (min(ct.shape) - 1))))
out["n_images_probe"] = int(known.sum())
if known.sum() > 20 and sub[known].origin.nunique() == 2:
    ys = (sub[known].origin == "online").astype(int).values
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    pr = cross_val_predict(LogisticRegression(max_iter=3000, C=0.5), X[known], ys, groups=sub[known].group_id, cv=cv)
    out["source_probe_balanced_acc"] = balanced_accuracy_score(ys, pr)
# F. cross-source: train label classifier on online images, test on own photos (classes present in both)
on = sub.origin == "online"; ph = sub.origin == "own_photo"
both = sorted(set(sub[on].label) & set(sub[ph].label))
if len(both) >= 2:
    tr, tst = on & sub.label.isin(both), ph & sub.label.isin(both)
    clf = LogisticRegression(max_iter=3000, C=0.5).fit(X[tr], sub[tr].label)
    # in-source reference: grouped CV within online images of the same classes
    ref = cross_val_predict(LogisticRegression(max_iter=3000, C=0.5), X[tr], sub[tr].label, groups=sub[tr].group_id, cv=StratifiedGroupKFold(5, shuffle=True, random_state=0))
    out.update(cross_source_classes=both, within_online_bal_acc=balanced_accuracy_score(sub[tr].label, ref),
               online_to_own_photo_bal_acc=balanced_accuracy_score(sub[tst].label, clf.predict(X[tst])), n_own_photo_test=int(tst.sum()))
print(json.dumps(out, indent=1, default=str)); json.dump(out, open(f"{OUT_DIR}/tables/source_probe_cross_source.json", "w"), indent=1, default=str)'''),
], "03_shortcut_analysis.ipynb")

nb([
    md("""# 03a · Foreground (textile) masks
Computes the U²-Net mask of every image once on CPU. Notebooks 03 and 05 reuse `results/masks/`."""),
    code(SETUP),
    code(r'''import numpy as np, pandas as pd
from PIL import Image
need = df if not SMOKE else df.groupby("label").head(2)
B.ensure_masks(need, f"{OUT_DIR}/masks", "grabcut" if SMOKE else "rembg")
f = pd.DataFrame(dict(image_id=need.image_id.values, label=need.label.values, mask_fraction=[np.array(Image.open(f"{OUT_DIR}/masks/{i}.png")).mean() / 255 for i in need.image_id]))
os.makedirs(f"{OUT_DIR}/tables", exist_ok=True); f.to_csv(f"{OUT_DIR}/tables/mask_fraction.csv", index=False)
print("failed masks (<5 %):", int((f.mask_fraction < .05).sum())); print(f.groupby("label").mask_fraction.describe().round(2))'''),
], "03a_foreground_masks.ipynb")

# ============================================================================ 04 annotator agreement
nb([
    md("""# 04 · Inter-annotator agreement (Fleiss' κ)
How reliable are the labels? Procedure:

1. **Step 1 (this notebook):** draw a stratified random sample of images (default 240), export a labelling
   sheet and a folder of the sample images. Labels and file names are hidden.
2. Each of the 3 experts labels the sample **independently** (they must not see each other's answers or the
   folder names). They fill `annotator_A.csv`, `annotator_B.csv`, `annotator_C.csv` (columns: `sample_id,label`).
3. **Step 2:** put the three CSVs in `results/annotation/` and run the rest of the notebook → Fleiss' κ,
   pairwise Cohen's κ, per-class agreement, agreement with the dataset label.

**Runtime:** CPU."""),
    code(SETUP),
    code(r'''import numpy as np, pandas as pd, shutil
ANN = f"{OUT_DIR}/annotation"; os.makedirs(f"{ANN}/images", exist_ok=True)
N_PER_CLASS = 30 if not SMOKE else 3          # 8 classes × 30 = 240 images (+ imitations below)
lab = df[df.label != B.HARD_NEG]
sample = pd.concat([g.sample(min(len(g), N_PER_CLASS), random_state=7) for _, g in lab.groupby("label")])
hn = df[df.label == B.HARD_NEG]
sample = pd.concat([sample, hn.sample(min(len(hn), 20 if not SMOKE else 2), random_state=7)]).sample(frac=1, random_state=7)
sample["sample_id"] = [f"S{i:03d}" for i in range(1, len(sample) + 1)]
if not os.path.exists(f"{ANN}/key.csv"):
    for r in sample.itertuples():
        B.load_rgb(r.path, 1024).save(f"{ANN}/images/{r.sample_id}.jpg", quality=92)
    sample[["sample_id", "image_id", "label"]].to_csv(f"{ANN}/key.csv", index=False)       # keep private
    sheet = sample[["sample_id"]].assign(label="")
    for a in "ABC": sheet.to_csv(f"{ANN}/annotator_{a}_TEMPLATE.csv", index=False)
    with open(f"{ANN}/INSTRUCTIONS.txt", "w") as f:
        f.write("Label every image in images/ independently. Allowed labels:\n" + "\n".join(B.CLASSES) +
                "\nUse Non_Manipuri for anything that is not one of the 7 documented Manipuri categories "
                "(including imitations). Do not discuss with the other annotators.\n")
print(len(sample), "images exported to", ANN)'''),
    md("## Step 2 — compute agreement (after the three CSVs are filled in)"),
    code(r'''from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
from sklearn.metrics import cohen_kappa_score
key = pd.read_csv(f"{ANN}/key.csv")
files = {a: f"{ANN}/annotator_{a}.csv" for a in "ABC"}
if SMOKE and not all(os.path.exists(f) for f in files.values()):      # simulate annotators for the smoke test
    rng = np.random.default_rng(0)
    truth = key.label.replace({B.HARD_NEG: "Non_Manipuri"})
    for a in "ABC":
        noisy = [t if rng.random() > .1 else rng.choice(B.CLASSES) for t in truth]
        pd.DataFrame({"sample_id": key.sample_id, "label": noisy}).to_csv(files[a], index=False)
if all(os.path.exists(f) for f in files.values()):
    A = key[["sample_id"]].copy()
    for a, f in files.items():
        A[a] = A.sample_id.map(pd.read_csv(f).set_index("sample_id").label)
    assert A[list("ABC")].isin(B.CLASSES).all().all(), "unknown label names in annotator files"
    codes = A[list("ABC")].apply(lambda c: c.map(B.CLASSES.index)).values
    table, _ = aggregate_raters(codes, n_cat=len(B.CLASSES))
    kappa = fleiss_kappa(table, method="fleiss")
    pair = {f"{x}-{y}": cohen_kappa_score(A[x], A[y]) for x, y in [("A", "B"), ("A", "C"), ("B", "C")]}
    A["majority"] = A[list("ABC")].mode(axis=1)[0]
    A["unanimous"] = A[list("ABC")].nunique(axis=1) == 1
    truth = key.label.replace({B.HARD_NEG: "Non_Manipuri"}).values
    print(f"Fleiss' kappa = {kappa:.3f}  (>0.80 almost perfect, 0.61-0.80 substantial)")
    print("pairwise Cohen's kappa:", {k: round(v, 3) for k, v in pair.items()})
    print(f"unanimous: {A.unanimous.mean():.1%} | majority == dataset label: {(A.majority.values == truth).mean():.1%}")
    A["dataset_label"] = truth
    display(A.groupby("dataset_label").unanimous.mean().rename("unanimous_rate").round(3))
    A.to_csv(f"{ANN}/agreement_details.csv", index=False)
    pd.Series(dict(fleiss_kappa=kappa, **pair, unanimous=A.unanimous.mean())).to_csv(f"{ANN}/agreement_summary.csv")
else:
    print("waiting for annotator_A.csv, annotator_B.csv, annotator_C.csv in", ANN)'''),
], "04_annotator_agreement.ipynb")

# ============================================================================ 05 textile-focused training
nb([
    md("""# 05 · Textile-focused training: does the model still work when it can only use the cloth?
This notebook asks whether the classifier learns the textile or the photo source/background. Notebook 03
*tests* trained models; this notebook *trains* three textile-focused variants of the best backbone with the
same 5-fold protocol, so their numbers are directly comparable with notebook 01.

| Variant | Training change | Question it answers |
|---|---|---|
| `+srcaug` | random JPEG quality, down/up-scaling and blur on training images | does accuracy survive when compression/resolution cues of online vs own photos are destroyed? |
| `+fgonly` | background replaced by grey (rembg mask) in training **and** testing | what can be learned from the textile alone? |
| `+patch` | texture-patch model: random high-res crops inside the textile mask; test = mean of a 3×3 patch grid | can weave/motif texture alone classify, and does it resist imitations better? |

The baseline is the plain backbone from notebook 01. Outputs: `tables/textile_variants.csv`,
`figures/fig_textile_variants.pdf`, `figures/fig_mask_examples.pdf`. Run notebook 02 again afterwards: the
variants then also appear in its main table, McNemar tests and hard-negative table.

**Runtime (T4):** masks ≈ 5 min once (shared with notebook 03); per variant ≈ 1–1.5 h for ConvNeXt-S
(`+patch` is the slowest). Resumable per fold, like notebook 01."""),
    code(SETUP),
    md("## Settings"),
    code(r'''import json, glob, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from PIL import Image
bm = f"{OUT_DIR}/tables/best_model.json"
BACKBONE = json.load(open(bm))["best_model"] if os.path.exists(bm) else "convnext_small"
VARIANTS = ["srcaug", "fgonly", "patch"]
MASK_METHOD = "rembg"
cfg.protocol = "A"
cfg.mask_dir = f"{OUT_DIR}/masks"          # same cache as notebook 03
if SMOKE:
    BACKBONE, MASK_METHOD, cfg.epochs = "smoke_tiny", "grabcut", 1
print("backbone:", BACKBONE, "| variants:", VARIANTS, "| masks:", MASK_METHOD)'''),
    md("## 1. Foreground (textile) masks"),
    code(r'''need = df
if SMOKE:   # only the images the smoke run touches
    parts = [B.split_for_fold(df, k, cfg) for k in cfg.folds]
    need = pd.concat([p for tup in parts for p in tup]).drop_duplicates("image_id")
B.ensure_masks(need, cfg.mask_dir, MASK_METHOD)
fgf = np.array([np.array(Image.open(f"{cfg.mask_dir}/{i}.png")).mean() / 255 for i in need.image_id])
print(f"mean textile fraction {fgf.mean():.2f} | failed masks (<5 % foreground, whole image used instead): {(fgf < .05).sum()}")
ex = need.groupby("label").head(1).head(8)
fig, ax = plt.subplots(2, len(ex), figsize=(1.9 * len(ex), 4))
for j, r in enumerate(ex.itertuples()):
    im = B.load_rgb(r.path); ax[0, j].imshow(im); ax[0, j].set_title(r.label.split("_")[0], fontsize=7)
    ax[1, j].imshow(B.foreground_only(cfg.mask_dir)(im, r.image_id))
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); os.makedirs(f"{OUT_DIR}/figures", exist_ok=True); plt.savefig(f"{OUT_DIR}/figures/fig_mask_examples.pdf", dpi=200); plt.show()'''),
    md("## 2. Train the variants (5-fold CV, resumable)"),
    code(r'''log_file = open(f"{OUT_DIR}/train_log.txt", "a")
def log(msg):
    print(msg); log_file.write(msg + "\n"); log_file.flush()
for v in VARIANTS:
    name = f"{BACKBONE}+{v}"; t0 = time.time()
    B.run_cv(name, df, cfg, log=log, save_ckpt=True)
    log(f"== {name} done in {(time.time() - t0) / 60:.1f} min")'''),
    md("""## 3. Comparison with the baseline
`acc_bg_removed` evaluates each model's fold checkpoints on test images whose background is replaced by grey;
`bg_gap` = accuracy − acc_bg_removed. A small gap means the model does not depend on the background.
(`+fgonly` is trained that way, and `+patch` only sees crops inside the mask, so their gap is not applicable.)"""),
    code(r'''names = [BACKBONE] + [f"{BACKBONE}+{v}" for v in VARIANTS]
fg = B.foreground_only(cfg.mask_dir)
rows = []
for m in names:
    folds = B.load_cv(OUT_DIR, "A", m)
    if not folds: print("missing", m); continue
    per = pd.DataFrame([B.classification_metrics(d["test_logits"], d["test_y"]) for d in folds])
    r = dict(model=m, folds=len(folds),
             accuracy=f"{per.accuracy.mean():.4f} ± {per.accuracy.std():.4f}",
             macro_f1=f"{per.macro_f1.mean():.4f} ± {per.macro_f1.std():.4f}",
             _acc=per.accuracy.mean(), _f1=per.macro_f1.mean(), _f1sd=per.macro_f1.std())
    imi, _ = B.imitation_report(folds, df)
    if imi: r.update({k: imi[k] for k in ("FAR_single", "AUROC_single", "AUROC_same_source_single", "FAR", "FAR_95CI", "AUROC_real_vs_imitation", "AUROC_same_source")})
    if B.variant(m) in ("", "srcaug"):
        accs = []
        for d in folds:
            ck = f"{OUT_DIR}/protocolA/{m}/model_fold{d['fold']}.pt"
            if not os.path.exists(ck): continue
            te = B.split_for_fold(df, d["fold"], cfg)[2]
            if SMOKE: te = te.groupby("label").head(4)
            net = B.build_model(m, pretrained=False); net.load_state_dict(torch.load(ck, map_location="cpu"))
            lg, y = B.predict_logits(net, B.make_loader(te, cfg, False, image_fn=fg, name=m))
            accs.append((lg.argmax(1) == y).mean())
        if accs:
            r["acc_bg_removed"] = float(np.mean(accs)); r["bg_gap"] = r["_acc"] - r["acc_bg_removed"]
    rows.append(r)
tv = pd.DataFrame(rows).set_index("model")
show = [c for c in ["folds", "accuracy", "macro_f1", "FAR", "FAR_95CI", "AUROC_real_vs_imitation", "AUROC_same_source", "acc_bg_removed", "bg_gap"] if c in tv]
display(tv[show].round(4)); os.makedirs(f"{OUT_DIR}/tables", exist_ok=True); tv[show].to_csv(f"{OUT_DIR}/tables/textile_variants.csv")
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].bar(range(len(tv)), tv._f1, yerr=tv._f1sd, capsize=3); ax[0].set_ylabel("macro-F1 (mean ± sd)")
if "FAR" in tv: ax[1].bar(range(len(tv)), tv.FAR, color="tab:red"); ax[1].set_ylabel("imitation false-accept rate")
for a in ax: a.set_xticks(range(len(tv))); a.set_xticklabels([("baseline" if "+" not in m else m.split("+")[1]) for m in tv.index], rotation=20)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/figures/fig_textile_variants.pdf"); plt.show()'''),
    md("""## How to read and report this
* **`+fgonly` and `+patch` close to the baseline** → the cloth carries the class information; the
  background is not needed. Report this as the answer to the shortcut question.
* **Large drop for `+fgonly`/`+patch`** → part of the baseline accuracy came from context; report it honestly.
* **`bg_gap` of the baseline ≫ `bg_gap` of `+srcaug`** → source-erasing augmentation reduces background/source reliance.
* **FAR:** if a textile-focused variant rejects more imitations than the baseline, that is a methodological
  contribution (texture-focused training for imitation screening). If not, say so: classifiers trained without
  imitations do not learn to reject them, which motivates the imitation set.
* Compare models with the paired McNemar test in notebook 02 (run it again after this notebook)."""),
], "05_textile_focused_training.ipynb")

# ============================================================================ 06 rigorous evaluation
nb([
    md("""# 06 · Rigorous evaluation: group bootstrap, worst-group accuracy and conformal screening
Reads the saved fold logits of notebooks 01 and 05 (no training, CPU is enough). Four analyses:

1. **Group (cluster) bootstrap.** Images of one product or photo session are correlated, so tests that treat
   images as independent (McNemar) are too optimistic. We resample whole similarity groups (`group_id`) and report
   95 % CIs for accuracy and macro-F1 and for the macro-F1 difference between the best model and every other model.
2. **Worst-group accuracy** over (class × origin) groups, as in the group-robustness literature: the accuracy of the
   weakest subgroup shows how much the source confound costs.
3. **Conformal screening.** For each fold the threshold on `s = 1 − p(Non_Manipuri)` is set on the validation fold so
   that at least 1 − α of genuine Manipuri items are accepted (split conformal, finite-sample guarantee). We check the
   guarantee on the test fold and report the imitation false-accept rate at that operating point: "if we may reject
   at most 5 % of genuine items, how many imitations get through?"
4. **Conformal prediction sets** (LAC): every image gets a set of classes that contains the true class with
   probability ≥ 1 − α. We report coverage, set size per class, and how often imitations get a set without Non_Manipuri.

Outputs: `tables/bootstrap_ci.csv`, `bootstrap_pairwise.csv`, `worst_group.csv`, `conformal_screening.csv`,
`conformal_sets.csv`, `figures/fig_screening_curve.pdf`."""),
    code(SETUP),
    code(r'''import json, glob, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import f1_score
PROTOCOL = "A"
bm = f"{OUT_DIR}/tables/best_model.json"
BEST = json.load(open(bm))["best_model"] if os.path.exists(bm) else ("smoke_tiny" if SMOKE else "convnext_small")
MODELS = sorted(os.path.basename(p) for p in glob.glob(f"{OUT_DIR}/protocol{PROTOCOL}/*") if glob.glob(f"{p}/fold*.npz"))
res = {m: B.load_cv(OUT_DIR, PROTOCOL, m) for m in MODELS}
res = {m: r for m, r in res.items() if r}
N_BOOT = 2000 if not SMOKE else 200
ALPHAS = [0.05, 0.10]
meta = df.set_index("image_id")
os.makedirs(f"{OUT_DIR}/tables", exist_ok=True); os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)
print("best:", BEST, "| models:", {m: len(r) for m, r in res.items()})'''),
    md("## 1. Group (cluster) bootstrap"),
    code(r'''def oof_frame(folds):
    T = [B.fit_temperature(d["val_logits"], d["val_y"]) for d in folds]
    ids = np.concatenate([d["test_ids"] for d in folds]); y = np.concatenate([d["test_y"] for d in folds])
    P = np.concatenate([B.softmax(d["test_logits"], t) for d, t in zip(folds, T)])
    return pd.DataFrame({"y": y, "pred": P.argmax(1)}, index=ids)
oof = {m: oof_frame(f) for m, f in res.items()}
common = sorted(set.intersection(*[set(o.index) for o in oof.values()]))   # same images for every model
groups = meta.loc[common, "group_id"].values
ug, inv = np.unique(groups, return_inverse=True)
members = [np.where(inv == g)[0] for g in range(len(ug))]
rng = np.random.default_rng(42)
boot_idx = [np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))]) for _ in range(N_BOOT)]
L = list(range(len(B.CLASSES)))
def stats(o, idx):
    y, p = o.y.values[idx], o.pred.values[idx]
    return (y == p).mean(), f1_score(y, p, average="macro", labels=L, zero_division=0)
rows, draws = [], {}
for m, o in oof.items():
    o = o.loc[common]; full = stats(o, np.arange(len(o)))
    bs = np.array([stats(o, i) for i in boot_idx]); draws[m] = bs[:, 1]
    rows.append(dict(model=m, n_images=len(o), n_groups=len(ug), accuracy=full[0],
                     acc_95CI=f"[{np.percentile(bs[:, 0], 2.5):.4f}, {np.percentile(bs[:, 0], 97.5):.4f}]",
                     macro_f1=full[1], f1_95CI=f"[{np.percentile(bs[:, 1], 2.5):.4f}, {np.percentile(bs[:, 1], 97.5):.4f}]"))
bci = pd.DataFrame(rows).set_index("model").sort_values("macro_f1", ascending=False); display(bci.round(4))
bci.to_csv(f"{OUT_DIR}/tables/bootstrap_ci.csv")
pw = []
for m in oof:
    if m == BEST: continue
    d = draws[BEST] - draws[m]
    pw.append(dict(comparison=f"{BEST} − {m}", f1_diff=bci.loc[BEST, "macro_f1"] - bci.loc[m, "macro_f1"],
                   diff_95CI=f"[{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]",
                   p_two_sided=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
pw = pd.DataFrame(pw); display(pw.round(4)); pw.to_csv(f"{OUT_DIR}/tables/bootstrap_pairwise.csv", index=False)
print("A difference is supported when its 95 % CI excludes 0.")'''),
    md("## 2. Worst-group accuracy over (class × origin)"),
    code(r'''MIN_N = 10 if not SMOKE else 3
wg = []
for m, o in oof.items():
    o = o.join(meta[["label", "origin"]])
    g = o.groupby(["label", "origin"]).apply(lambda x: pd.Series({"n": len(x), "acc": (x.y == x.pred).mean()}))
    g = g[g.n >= MIN_N]
    worst = g.acc.idxmin()
    wg.append(dict(model=m, mean_group_acc=g.acc.mean(), worst_group_acc=g.acc.min(), worst_group=f"{worst[0]} / {worst[1]}",
                   n_groups=len(g)))
    if m == BEST: display(g.round(3)); g.to_csv(f"{OUT_DIR}/tables/group_accuracy_{BEST}.csv")
wg = pd.DataFrame(wg).set_index("model"); display(wg.round(4)); wg.to_csv(f"{OUT_DIR}/tables/worst_group.csv")'''),
    md("""## 3. Conformal screening (accept genuine items with guaranteed rate 1 − α)
Score `s = 1 − p(Non_Manipuri)` after temperature scaling. On the validation fold, take the genuine Manipuri
scores, sort them, and set the threshold τ to the ⌊α(n+1)⌋-th smallest; then P(s ≥ τ) ≥ 1 − α for a new
genuine item from the same distribution. Imitations with s ≥ τ are false accepts. Every fold model scores all
imitations in protocol A, so FAR is reported as mean ± std over folds. `genuine_accept_online` checks the guarantee
on online genuine items only (same source as the imitations)."""),
    code(r'''def conformal_tau(scores, alpha):
    s = np.sort(scores); k = int(np.floor(alpha * (len(s) + 1)))
    return -np.inf if k < 1 else s[k - 1]
rows, curves = [], {}
for m, folds in res.items():
    for a in ALPHAS:
        per = []
        for d in folds:
            T = B.fit_temperature(d["val_logits"], d["val_y"])
            pv = B.softmax(d["val_logits"], T); pt = B.softmax(d["test_logits"], T)
            gv = d["val_y"] != B.NON_MANIPURI; gt = d["test_y"] != B.NON_MANIPURI
            tau = conformal_tau(1 - pv[gv, B.NON_MANIPURI], a)
            st = 1 - pt[:, B.NON_MANIPURI]
            onl = (meta.loc[d["test_ids"], "origin"] == "online").values
            r = dict(fold=d["fold"], tau=tau, genuine_accept=(st[gt] >= tau).mean(),
                     genuine_accept_online=(st[gt & onl] >= tau).mean() if (gt & onl).any() else np.nan,
                     non_manipuri_FAR=(st[~gt] >= tau).mean() if (~gt).any() else np.nan)
            if len(d["hn_ids"]):
                sh = 1 - B.softmax(d["hn_logits"], T)[:, B.NON_MANIPURI]; r["imitation_FAR"] = (sh >= tau).mean()
            per.append(r)
        per = pd.DataFrame(per)
        out = dict(model=m, alpha=a, target_genuine_accept=1 - a, folds=len(per))
        for c in ["genuine_accept", "genuine_accept_online", "non_manipuri_FAR", "imitation_FAR"]:
            if c in per: out[c] = f"{per[c].mean():.3f} ± {per[c].std():.3f}"
        rows.append(out)
    # screening curve (pooled over folds, temperature-scaled)
    Ts = [B.fit_temperature(d["val_logits"], d["val_y"]) for d in folds]
    sg = np.concatenate([1 - B.softmax(d["test_logits"], t)[d["test_y"] != B.NON_MANIPURI, B.NON_MANIPURI] for d, t in zip(folds, Ts)])
    sh = np.concatenate([1 - B.softmax(d["hn_logits"], t)[:, B.NON_MANIPURI] for d, t in zip(folds, Ts) if len(d["hn_ids"])])
    if len(sh):
        th = np.unique(np.r_[sg, sh]); curves[m] = ([(sg >= t).mean() for t in th], [(sh >= t).mean() for t in th])
cs = pd.DataFrame(rows); display(cs); cs.to_csv(f"{OUT_DIR}/tables/conformal_screening.csv", index=False)
plt.figure(figsize=(4.2, 3.6))
for m, (ga, fa) in curves.items():
    plt.plot(fa, ga, label=m, lw=2 if m == BEST else 1)
for a in ALPHAS: plt.axhline(1 - a, ls=":", c="grey", lw=.8)
plt.xlabel("imitation false-accept rate"); plt.ylabel("genuine acceptance rate"); plt.legend(fontsize=6)
plt.title("Screening curve (dotted: conformal targets)", fontsize=9); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/fig_screening_curve.pdf"); plt.show()'''),
    md("""## 4. Conformal prediction sets (LAC, α = 0.10)
Nonconformity = 1 − p(true class) on the validation fold; q̂ is its ⌈(n+1)(1−α)⌉-th smallest value; the
prediction set of an image is every class with p ≥ 1 − q̂. Large sets mark images that the model cannot place;
an imitation whose set excludes Non_Manipuri is a confident false accept."""),
    code(r'''A_SET = 0.10
def lac_q(pv, yv, a):
    s = np.sort(1 - pv[np.arange(len(yv)), yv]); k = int(np.ceil((len(s) + 1) * (1 - a)))
    return 1.0 if k > len(s) else s[k - 1]
rows = []
for m, folds in res.items():
    cov, size, ycat, hn_no_non, hn_size = [], [], [], [], []
    for d in folds:
        T = B.fit_temperature(d["val_logits"], d["val_y"]); q = lac_q(B.softmax(d["val_logits"], T), d["val_y"], A_SET)
        pt = B.softmax(d["test_logits"], T); S = pt >= 1 - q
        cov.append(S[np.arange(len(d["test_y"])), d["test_y"]]); size.append(S.sum(1)); ycat.append(d["test_y"])
        if len(d["hn_ids"]):
            Sh = B.softmax(d["hn_logits"], T) >= 1 - q
            hn_no_non.append(~Sh[:, B.NON_MANIPURI]); hn_size.append(Sh.sum(1))
    cov, size, ycat = np.concatenate(cov), np.concatenate(size), np.concatenate(ycat)
    r = dict(model=m, alpha=A_SET, coverage=cov.mean(), mean_set_size=size.mean(), singleton_rate=(size == 1).mean())
    r.update({f"cov_{c}": cov[ycat == i].mean() for i, c in enumerate(B.CLASSES) if (ycat == i).any()})
    if hn_no_non:
        r["imitation_set_without_Non_Manipuri"] = np.concatenate(hn_no_non).mean(); r["imitation_mean_set_size"] = np.concatenate(hn_size).mean()
    rows.append(r)
cps = pd.DataFrame(rows).set_index("model"); display(cps.round(3)); cps.to_csv(f"{OUT_DIR}/tables/conformal_sets.csv")
print("coverage should be close to", 1 - A_SET, "(per-class coverage can be lower for small classes)")'''),
    md("""## How to report this (Results → *Rigorous evaluation*)
* Quote macro-F1 with the **group-bootstrap CI**; call a model better only if the CI of the difference excludes 0.
* Report **worst-group accuracy** next to mean accuracy; name the worst (class, origin) group.
* Report the **conformal operating point**: "at a guaranteed 95 % genuine acceptance, x % of imitation listings
  are accepted (fold mean ± sd)", and check that `genuine_accept_online` is also ≈ 95 %.
* Report **coverage and mean set size** of the 90 % prediction sets, and the share of imitations whose set
  excludes Non_Manipuri (confident false accepts)."""),
], "06_rigorous_evaluation.ipynb")

# ============================================================================ 07 session-disjoint evaluation
nb([
    md("""# 07 · Session-disjoint evaluation of the best model
The main folds keep near-duplicates (pHash groups) together, but photos of *different* items from one shooting session
share floor, light and camera and can fall into different folds. Two stricter tests with the same training recipe:
1. **Leave-location-out.** All photos from one place are held out; the model never sees that place.
2. **Strict-group 5-fold CV.** Groups = pHash groups merged with whole own-photo sessions and with clusters of similar
   DINOv2 embeddings (same seller backdrop / same product), so that look-alike scenes never cross folds."""),
    code(SETUP),
    code(r'''import json, time, numpy as np, pandas as pd, torch, timm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.cluster import AgglomerativeClustering
BEST = "convnext_small" if not SMOKE else "smoke_tiny"
lab = df[df.label != B.HARD_NEG].reset_index(drop=True); hn = df[df.label == B.HARD_NEG].reset_index(drop=True)
R = f"{OUT_DIR}/session_disjoint"; os.makedirs(R, exist_ok=True); os.makedirs(f"{OUT_DIR}/tables", exist_ok=True)
def fit_eval(tag, tr, va, te):
    f = f"{R}/{tag}.npz"
    if os.path.exists(f): return np.load(f, allow_pickle=True)
    if SMOKE: tr, va, te = [x.groupby("label").head(3) for x in (tr, va, te)]
    print(f"[{tag}] train {len(tr)} val {len(va)} test {len(te)}", flush=True)
    model, _ = B.train_fold(BEST, tr, va, cfg, log=lambda m: None)
    lv, yv = B.predict_logits(model, B.make_loader(va, cfg, False)); lt, yt = B.predict_logits(model, B.make_loader(te, cfg, False))
    h = hn if not SMOKE else hn.head(4); lh, _ = B.predict_logits(model, B.make_loader(h, cfg, False))
    np.savez_compressed(f, val_logits=lv, val_y=yv, test_logits=lt, test_y=yt, test_ids=te.image_id.values, hn_logits=lh, hn_ids=h.image_id.values)
    del model; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return np.load(f, allow_pickle=True)'''),
    md("## 1. Leave-location-out"),
    code(r'''LOCS = {"sylhet_market": ["sylhet_market"], "home": ["home_smartphone"], "komolganj_family": ["komolganj", "family_collection"],
        "all_own_photos": ["sylhet_market", "home_smartphone", "komolganj", "family_collection", "unconfirmed"]}
rows = []
for tag, ls in LOCS.items():
    te = lab[lab.location.isin(ls)]; rest = lab[~lab.location.isin(ls) & ~lab.group_id.isin(te.group_id)]
    a, b = next(StratifiedGroupKFold(6, shuffle=True, random_state=42).split(rest, rest.label, rest.group_id))
    d = fit_eval(f"lolo_{tag}", rest.iloc[a], rest.iloc[b], te)
    y, p = d["test_y"], d["test_logits"].argmax(1); rec = [(p[y == c] == c).mean() for c in np.unique(y)]
    rows.append(dict(held_out=tag, n_test=len(y), classes=len(rec), accuracy=(y == p).mean(), balanced_accuracy=np.mean(rec),
                     called_non_manipuri=(p[y != B.NON_MANIPURI] == B.NON_MANIPURI).mean(),
                     per_class={B.CLASSES[c]: round(float(r), 3) for c, r in zip(np.unique(y), rec)}, imitation_FAR=(d["hn_logits"].argmax(1) != B.NON_MANIPURI).mean()))
lo = pd.DataFrame(rows); print(lo.to_string()); lo.to_csv(f"{OUT_DIR}/tables/leave_location_out.csv", index=False)'''),
    md("## 2. Strict groups"),
    code(r'''fx = timm.create_model("vit_small_patch14_dinov2.lvd142m" if not SMOKE else "resnet18.a1_in1k", pretrained=True, num_classes=0, **({"img_size": 224} if not SMOKE else {})).to(B.device()).eval()
with torch.no_grad(): X = np.concatenate([fx(x.to(B.device())).float().cpu().numpy() for x, _ in B.make_loader(lab, cfg, False)])
X /= np.linalg.norm(X, axis=1, keepdims=True)
own = lab.origin != "online"
sess = np.where(own, np.where(lab.capture_date.astype(str).str.match(r"\d{4}-"), "S:" + lab.location.astype(str) + lab.capture_date.astype(str), "S:" + lab.location.astype(str) + lab.label), "")
def strict_groups(thr):
    cl = AgglomerativeClustering(None, metric="cosine", linkage="average", distance_threshold=thr).fit_predict(X)
    par = list(range(len(lab)))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for key in (cl, lab.group_id.values, sess):
        first = {}
        for i, k in enumerate(key):
            if k == "": continue
            if k in first: par[find(i)] = find(first[k])
            else: first[k] = i
    return np.array([find(i) for i in range(len(lab))])
for thr in (.40, .35, .30, .25, .20, .15, .10):        # loosest clustering whose largest merged group stays below 15 % of the data
    g = strict_groups(thr); big = np.bincount(g).max()
    print(f"threshold {thr}: {len(set(g))} groups, largest {big}")
    if big < .15 * len(lab): break
json.dump(dict(threshold=thr, groups=len(set(g)), largest=int(big)), open(f"{OUT_DIR}/tables/strict_groups.json", "w"))
lab["strict_group"] = g; lab["strict_fold"] = -1
for k, (_, t) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(lab, lab.label, g)): lab.loc[t, "strict_fold"] = k
lab[["image_id", "strict_group", "strict_fold"]].to_csv(f"{OUT_DIR}/tables/strict_folds.csv", index=False); print(pd.crosstab(lab.label, lab.strict_fold))
rows = []
for k in range(5 if not SMOKE else 1):
    v = (k + 1) % 5; d = fit_eval(f"strict_fold{k}", lab[~lab.strict_fold.isin([k, v])], lab[lab.strict_fold == v], lab[lab.strict_fold == k])
    m = B.classification_metrics(d["test_logits"], d["test_y"]); m.update(fold=k, imitation_FAR=(d["hn_logits"].argmax(1) != B.NON_MANIPURI).mean()); rows.append(m)
st = pd.DataFrame(rows); st.to_csv(f"{OUT_DIR}/tables/strict_group_cv.csv", index=False)
print(st[["accuracy", "balanced_accuracy", "macro_f1", "imitation_FAR"]].agg(["mean", "std"]).round(4))'''),
], "07_session_disjoint.ipynb")

# ============================================================================ 08 hybrid look-alike gate
nb([
    md("""# 08 · Hybrid look-alike gate with few examples
Design fixed before looking at any result. Two experts give a score "is this Manipuri?":
* **Classifier margin**: log-odds of *any Manipuri class* against *other textiles* from the fine-tuned ConvNeXt-S (saved logits).
* **Gate margin**: logistic regression (C = 0.5, balanced classes) on frozen DINOv2 ViT-S/14 features; positives = genuine training
  images, negatives = other textiles + *k* look-alikes. Look-alikes together get the same weight as the other textiles.
* **Hybrid** = sum of the two margins, each standardised on the validation fold (labelled images only).

The acceptance threshold is set on genuine validation images (95 % / 90 % target). For test fold *f*, look-alikes for training come only from
look-alike folds other than *f* and the validation fold; fold *f*'s look-alikes are the test set. k = 0, 5, 10, 20, all; 20 random draws."""),
    code(SETUP),
    code(r'''import numpy as np, pandas as pd, torch, timm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.special import logsumexp
BEST = "convnext_small" if not SMOKE else "smoke_tiny"; NON = B.NON_MANIPURI; OTHER = [i for i in range(len(B.CLASSES)) if i != NON]
folds = B.load_cv(OUT_DIR, "A", BEST); folds = sorted(folds, key=lambda d: int(d["fold"])); print("folds", [int(d["fold"]) for d in folds])
fx = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).to(B.device()).eval()
with torch.no_grad(): X = np.concatenate([fx(x.to(B.device())).float().cpu().numpy() for x, _ in B.make_loader(df, cfg, False)])
X /= np.linalg.norm(X, axis=1, keepdims=True); pos = {i: j for j, i in enumerate(df.image_id)}; np.savez_compressed(f"{OUT_DIR}/dinov2_features.npz", X=X, ids=df.image_id.values)'''),
    code(r'''conv = lambda z: logsumexp(z[:, OTHER], axis=1) - z[:, NON]
at = lambda ids: X[[pos[i] for i in ids]]
hnf = df.set_index("image_id").hn_fold
rows, sel = [], []
for d in folds:
    f = int(d["fold"]); v = (f + 1) % 5
    tr, va, te, _ = B.split_for_fold(df, f, cfg); assert set(te.image_id) == set(d["test_ids"])
    gv, gt = d["val_y"] != NON, d["test_y"] != NON
    h_ids = np.array([i for i in d["hn_ids"] if hnf[i] == f]); hz = d["hn_logits"][[list(d["hn_ids"]).index(i) for i in h_ids]]
    pool = np.array([i for i in d["hn_ids"] if hnf[i] not in (f, v)])
    cv_, ct, ch = conv(d["val_logits"]), conv(d["test_logits"]), conv(hz)
    Xt, yt = at(tr.image_id), (tr.label != "Non_Manipuri").astype(int).values
    for k in (0, 5, 10, 20, len(pool)):
        for rep in range(1 if k in (0, len(pool)) else 20):
            pick = np.random.default_rng(1000 * f + 10 * k + rep).choice(pool, k, replace=False)
            XX, yy = np.r_[Xt, at(pick)], np.r_[yt, np.zeros(k, int)]
            n1, n0 = yt.sum(), (yt == 0).sum(); w = np.r_[np.where(yt == 1, .5 / n1, (.25 if k else .5) / n0), np.full(k, .25 / max(k, 1))] * len(yy)
            g = LogisticRegression(C=0.5, max_iter=5000).fit(XX, yy, sample_weight=w).decision_function
            gv_, gt_, gh = g(at(d["val_ids"])), g(at(d["test_ids"])), g(at(h_ids))
            st = lambda a, ref: (a - ref.mean()) / ref.std()
            S = {"classifier": (cv_, ct, ch), "gate": (gv_, gt_, gh), "hybrid": tuple(st(a, cv_) + st(b, gv_) for a, b in zip((cv_, ct, ch), (gv_, gt_, gh)))}
            for m, (sv, s_t, sh) in S.items():
                if m == "classifier" and k: continue
                for a in (.05, .10):
                    q = np.sort(sv[gv]); tau = q[int(np.floor(a * (len(q) + 1))) - 1]
                    rows.append(dict(method=m, k="all" if k == len(pool) else k, rep=rep, fold=f, alpha=a, n_gen=gt.sum(), gen_acc=(s_t[gt] >= tau).sum(), n_oth=(~gt).sum(), oth_acc=(s_t[~gt] >= tau).sum(),
                                     n_hn=len(sh), hn_acc=(sh >= tau).sum(), auroc=roc_auc_score(np.r_[np.ones(gt.sum()), np.zeros(len(sh))], np.r_[s_t[gt], sh])))
                    sel += [dict(method=m, k="all" if k == len(pool) else k, rep=rep, alpha=a, image_id=i, accepted=bool(x)) for i, x in zip(h_ids, sh >= tau)]
r = pd.DataFrame(rows); r["k"] = r.k.astype(str)
p = r.groupby(["method", "k", "alpha", "rep"]).agg(g=("gen_acc", "sum"), ng=("n_gen", "sum"), o=("oth_acc", "sum"), no=("n_oth", "sum"), h=("hn_acc", "sum"), nh=("n_hn", "sum"), auroc=("auroc", "mean")).reset_index()
p["genuine"], p["other"], p["lookalike"] = p.g / p.ng, p.o / p.no, p.h / p.nh
t = p.groupby(["method", "k", "alpha"])[["genuine", "other", "lookalike", "auroc"]].agg(["mean", "std"]); t.columns = ["_".join(c) for c in t.columns]
os.makedirs(f"{OUT_DIR}/tables", exist_ok=True); t.to_csv(f"{OUT_DIR}/tables/hybrid_gate.csv"); pd.DataFrame(sel).to_csv(f"{OUT_DIR}/tables/hybrid_gate_decisions.csv", index=False)
print((t * 100).round(1).to_string())'''),
], "08_hybrid_gate.ipynb")

# ============================================================================ 09 strict replication of three-view screening
nb([
    md("""# 09 · Strict replication of three-view screening (design fixed in advance)
* Folds: the strict groups of notebook 07 (whole own-photo sessions + DINOv2 look-alike clusters + pHash groups).
* No checkpoint selection: every model keeps its final (20th) epoch, so the validation fold is used **only** to fit the temperature and the threshold.
* Systems: global ConvNeXt-S (seeds 42, 7, 2024), source-robust and texture views. Three-view = global(42) + source-robust + texture; control = three global seeds.
* PART a / b split the work over two GPU sessions. Each part also trains its view on the 'all own photos held out' split of notebook 07."""),
    code(SETUP),
    code(r'''import time, numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedGroupKFold
PART = "a"
cfg.extra["select"] = "last"; cfg.protocol = "A"; cfg.mask_dir = f"{OUT_DIR}/masks"
sf = pd.read_csv(f"{OUT_DIR}/tables/strict_folds.csv").set_index("image_id").strict_fold
df.loc[df.label != B.HARD_NEG, "fold"] = df.loc[df.label != B.HARD_NEG, "image_id"].map(sf).astype(int)
assert (df[df.label != B.HARD_NEG].fold >= 0).all()
BK = "convnext_small" if not SMOKE else "smoke_tiny"
JOBS = {"a": [(BK, 42), (BK + "+srcaug", 42), (BK, 7)], "b": [(BK + "+patch", 42), (BK, 2024)]}[PART]
if any("patch" in n for n, _ in JOBS): B.ensure_masks(df, cfg.mask_dir, "rembg" if not SMOKE else "grabcut")
log = print
for name, seed in JOBS:
    cfg.seed = seed; cfg.out_dir = f"{OUT_DIR}/strict/seed{seed}"; t0 = time.time()
    B.run_cv(name, df, cfg, log=lambda m: None, save_ckpt=False); log(f"== strict {name} seed {seed}: {(time.time() - t0) / 60:.1f} min")
cfg.out_dir = OUT_DIR; cfg.seed = 42'''),
    md("## Same view trained without any own photographs (split of notebook 07)"),
    code(r'''lab = df[df.label != B.HARD_NEG].reset_index(drop=True); hn = df[df.label == B.HARD_NEG].reset_index(drop=True)
own = ["sylhet_market", "home_smartphone", "komolganj", "family_collection", "unconfirmed"]
te = lab[lab.location.isin(own)]; rest = lab[~lab.location.isin(own) & ~lab.group_id.isin(te.group_id)]
a, b = next(StratifiedGroupKFold(6, shuffle=True, random_state=42).split(rest, rest.label, rest.group_id)); tr, va = rest.iloc[a], rest.iloc[b]
if SMOKE: tr, va, te, hn = [x.groupby("label").head(3) for x in (tr, va, te, hn)]
os.makedirs(f"{OUT_DIR}/session_disjoint", exist_ok=True)
for name in [n for n, s in JOBS if "+" in n]:
    f = f"{OUT_DIR}/session_disjoint/lolo_all_own_photos_{name.split('+')[1]}.npz"
    if os.path.exists(f): continue
    cfg.extra["select"] = None; cfg.seed = 42
    model, _ = B.train_fold(name, tr, va, cfg, log=lambda m: None)
    L = lambda d: B.predict_logits(model, B.make_loader(d, cfg, False, name=name))
    (lv, yv), (lt, yt), (lh, _) = L(va), L(te), L(hn)
    np.savez_compressed(f, val_logits=lv, val_y=yv, val_ids=va.image_id.values, test_logits=lt, test_y=yt, test_ids=te.image_id.values, hn_logits=lh, hn_ids=hn.image_id.values)
    print("saved", f, "acc", (lt.argmax(1) == yt).mean())'''),
], "09_strict_replication.ipynb")

# ============================================================================ 10 binary baseline
nb([
    md("""# 10 · Binary baseline: one ConvNeXt-S trained on "Manipuri vs. other textiles"
Same folds, recipe and checkpoint rule as the main protocol, but all seven Manipuri categories are merged into one class. No look-alikes in training."""),
    code(SETUP),
    code(r'''import time, numpy as np
BK = "convnext_small" if not SMOKE else "smoke_tiny"; cfg.protocol = "A"; cfg.out_dir = f"{OUT_DIR}/binary"
d2 = df.copy(); d2.loc[~d2.label.isin(["Non_Manipuri", B.HARD_NEG]), "label"] = B.CLASSES[0]      # one merged Manipuri class
_w = B.class_weights
def two_class_weights(tr):                       # inverse frequency over the two classes present; absent outputs get weight 0
    n = tr.label.value_counts(); return torch.tensor([len(tr) / (2 * n[c]) if c in n.index else 0.0 for c in B.CLASSES], dtype=torch.float32)
import torch; B.class_weights = two_class_weights
t0 = time.time(); B.run_cv(BK, d2, cfg, log=print, save_ckpt=False); print(f"done in {(time.time() - t0) / 60:.1f} min")
F = B.load_cv(cfg.out_dir, "A", BK, folds=cfg.folds)
print("binary accuracy", np.mean([(f["test_logits"].argmax(1) == f["test_y"]).mean() for f in F]), "look-alikes accepted", np.mean([(f["hn_logits"].argmax(1) != B.NON_MANIPURI).mean() for f in F]))'''),
], "10_binary_baseline.ipynb")
