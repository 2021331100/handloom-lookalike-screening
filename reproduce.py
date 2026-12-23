"""One command to recompute the paper's main numbers from the saved model predictions (no images, no GPU).
Usage: python reproduce.py      exit code 0 = every check passed"""
import os, sys, subprocess, numpy as np, pandas as pd
R = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, R + "/notebooks"); import bvrb_lib as B
L = R + "/kaggle/logs/"; N = B.NON_MANIPURI; bad = []
def check(name, got, paper, tol=0.051):
    ok = abs(got - paper) <= tol; bad.extend([] if ok else [name]); print(f"{'ok  ' if ok else 'FAIL'} {name}: recomputed {got:.1f}, paper {paper}")
from sklearn.metrics import f1_score
load = lambda p, proto, m: sorted(B.load_cv(L + p, proto, m), key=lambda d: int(d["fold"]))
print("== Table II: six models, most probable class (accuracy, macro-F1, other textiles accepted, look-alikes accepted; %)")
T2 = {"convnext_small": (97.8, 98.0, 1.4, 39.8), "vit_base": (97.4, 97.5, 0.5, 57.4), "dinov2_probe": (95.4, 96.3, 6.8, 59.1),
      "resnet50": (92.8, 93.2, 13.6, 45.2), "efficientnet_b0": (91.4, 91.2, 12.7, 69.2), "cnn_scratch": (75.9, 76.2, 52.9, 88.5)}
for m, want in T2.items():
    F = load("bvrb-02a-results/results", "A", m); assert len(F) == 5, m
    r = np.mean([[(d["test_logits"].argmax(1) == d["test_y"]).mean(), f1_score(d["test_y"], d["test_logits"].argmax(1), average="macro"),
                  (d["test_logits"][d["test_y"] == N].argmax(1) != N).mean(), (d["hn_logits"].argmax(1) != N).mean()] for d in F], 0) * 100
    for lab, a, b in zip(("accuracy", "macro-F1", "other textiles", "look-alikes"), r, want): check(f"{m} {lab}", a, b)
print("== Training with look-alikes (each look-alike scored by its own fold)")
meta = B.load_metadata(B.CFG(data_root=R + "/data/BVRB-Manipuri-v2")).set_index("image_id")
A, P = load("bvrb-02a-results/results", "A", "convnext_small"), load("bvrb-01c-protocol-b/results", "B", "convnext_small")
check("accepted without look-alike training", sum(((d["hn_logits"].argmax(1) != N) & (meta.loc[d["hn_ids"], "hn_fold"].values == int(d["fold"]))).sum() for d in A), 37, 0)
check("accepted with look-alike training", sum((d["hn_logits"].argmax(1) != N).sum() for d in P), 6, 0)
print("== New places: 188 dated phone photographs, models trained on online images only")
V = [np.load(L + p, allow_pickle=True) for p in ("bvrb-07-session-disjoint/results/session_disjoint/lolo_all_own_photos.npz",
     "bvrb-09a-strict/results/session_disjoint/lolo_all_own_photos_srcaug.npz", "bvrb-09b-strict/results/session_disjoint/lolo_all_own_photos_patch.npz")]
q = (meta.loc[V[0]["test_ids"], "release"] == "public").values; y = V[0]["test_y"]; assert q.sum() == 188
lp = np.mean([np.log(np.clip(B.softmax(d["test_logits"], B.fit_temperature(d["val_logits"], d["val_y"])), 1e-12, 1)) for d in V], 0)
check("global model correct", (V[0]["test_logits"].argmax(1) == y)[q].sum(), 153, 0); check("three-view correct", (lp.argmax(1) == y)[q].sum(), 169, 0)
print("== Tables II-IV and supporting analyses: rerun the analysis scripts and compare with results/")
for s, f in (("ood_baselines", "ood_baselines.csv"), ("fusion", "fusion_results.csv"), ("strict", "strict_results.csv"), ("fusion_rules", "fusion_rules.csv"), ("binary", "binary_results.csv"), ("react_ash", "react_ash.csv"), ("energy_models", "energy_models.csv"), ("fair_ood", "fair_ood.csv"), ("fair_strict", "fair_strict.csv"), ("final_checks", "final_checks.csv")):
    p = subprocess.run([sys.executable, "-W", "ignore", f"{R}/analysis/{s}.py"], capture_output=True, text=True)
    if p.returncode: print(p.stderr[-600:]); bad.append(s); print("FAIL", s); continue
    same = open(f"{R}/analysis/{f}").read() == open(f"{R}/results/{f}").read()
    if not same:
        a, b = (pd.read_csv(x).select_dtypes("number") for x in (f"{R}/analysis/{f}", f"{R}/results/{f}")); same = a.shape == b.shape and np.allclose(a, b, atol=1e-3, equal_nan=True)
    os.remove(f"{R}/analysis/{f}"); bad.extend([] if same else [s]); print("ok  " if same else "FAIL", f"analysis/{s}.py reproduces results/{f}")
print("\nALL CHECKS PASSED" if not bad else f"\n{len(bad)} CHECKS FAILED: {bad}"); sys.exit(bool(bad))
