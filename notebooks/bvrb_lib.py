"""Shared code for the BVRB-Manipuri experiments.

All notebooks import this file so that data loading, models, training and metrics are identical
across experiments. Keep it next to the notebooks (Colab: in the same Drive folder).

Protocol (what the paper reports):
  * 8 classes = 7 Manipuri categories + Non_Manipuri.
  * 5-fold cross-validation, folds assigned by `product_group` (near-identical / same-session images
    never cross folds), stratified by label. Fold k = test, fold (k+1) % 5 = validation, rest = train.
    Every labelled image is therefore tested exactly once (out-of-fold predictions).
  * Hard negatives (Manipuri-style imitations) are NEVER used for training in protocol A; every fold
    model scores them, and we report the false-accept rate (predicted as any Manipuri class).
  * Protocol B (optional) adds hard negatives to the Non_Manipuri class with their own grouped folds,
    to measure how much training on imitations lowers false acceptance.

Model names: "<backbone>" or "<backbone>+<variant>". Textile-focused variants (notebook 05):
  * +srcaug  source-erasing augmentation (random JPEG quality, down/up-scaling, blur) during training, so
             compression/resolution cues of online vs own photos cannot be learned;
  * +fgonly  background replaced by grey (foreground mask) in training AND testing;
  * +patch   texture-patch model: trains on high-resolution crops sampled inside the textile mask and
             predicts by averaging the logits of a 3x3 grid of patches.
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset

Image.MAX_IMAGE_PIXELS = None

CLASSES = [
    "Chakchabi_Leifanek",
    "Fanek_Lahing",
    "Inafi_Wangkhei",
    "Khudei_Pheisom",
    "Leitereng_Kajenglei",
    "Manipuri_Saree",
    "Pollei_Potloi",
    "Non_Manipuri",
]
NON_MANIPURI = CLASSES.index("Non_Manipuri")
HARD_NEG = "Hard_Negative"

# timm model names; DINOv2 is used as a frozen linear probe, the rest are fine-tuned.
MODELS = {
    "convnext_small": "convnext_small.fb_in22k_ft_in1k",
    "vit_base": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
    "resnet50": "resnet50.a1_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "dinov2_probe": "vit_small_patch14_dinov2.lvd142m",
    "cnn_scratch": None,
    # tiny model used only for smoke tests on CPU
    "smoke_tiny": "resnet18.a1_in1k",
}


def backbone(name: str) -> str:
    return name.split("+")[0]


def variant(name: str) -> str:
    return name.split("+")[1] if "+" in name else ""


@dataclass
class CFG:
    data_root: str = "/content/BVRB-Manipuri-v2"   # folder that contains metadata.csv and images/
    out_dir: str = "/content/drive/MyDrive/BVRB_results"
    img_size: int = 224
    epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-4            # fine-tuning LR (AdamW); the linear probe / scratch CNN use lr_head
    lr_head: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    class_weighted_loss: bool = True   # handles imbalance without duplicating images
    num_workers: int = 2
    seed: int = 42
    folds: tuple = (0, 1, 2, 3, 4)
    amp: bool = True
    max_train_images: int | None = None   # smoke tests only
    patience: int | None = None           # early stopping on val macro-F1 (None = off)
    protocol: str = "A"                   # "A": hard negatives test-only; "B": add them to Non_Manipuri
    mask_dir: str | None = None           # foreground masks (<image_id>.png), needed by +fgonly / +patch
    patch_max_side: int = 1024            # resolution the +patch model crops from
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------- utils
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_metadata(cfg: CFG) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(cfg.data_root, "metadata.csv"))
    df["path"] = df["file"].map(lambda f: os.path.join(cfg.data_root, f))
    # origin: online vs own photograph. Uses the location confirmed by the collectors where available,
    # otherwise the source detected from EXIF/filenames.
    own = {"home_smartphone", "sylhet_market", "komolganj", "family_collection"}
    loc = df["location"].fillna("").astype(str) if "location" in df else pd.Series("", index=df.index)
    det = df["source_type"].map({"online": "online", "smartphone_capture": "own_photo", "camera_capture": "own_photo"}).fillna("unconfirmed")
    df["origin"] = [("online" if l == "online" else "own_photo" if l in own else d) if l else d for l, d in zip(loc, det)]
    missing = df.loc[~df["path"].map(os.path.exists), "file"].tolist()
    if (missing) and os.path.isdir(os.path.join(cfg.data_root, "images")):   # analyses of saved predictions run without images
        raise FileNotFoundError(f"{len(missing)} images listed in metadata.csv are missing, e.g. {missing[:3]}")
    return df


def split_for_fold(df: pd.DataFrame, k: int, cfg: CFG):
    """Return (train, val, test, hardneg) data frames for fold k."""
    lab = df[df["label"] != HARD_NEG].copy()
    hn = df[df["label"] == HARD_NEG].copy()
    n_folds = int(lab["fold"].max()) + 1
    v = (k + 1) % n_folds
    test = lab[lab["fold"] == k]
    val = lab[lab["fold"] == v]
    train = lab[(lab["fold"] != k) & (lab["fold"] != v)]
    if cfg.protocol == "B":
        hn_lab = hn.assign(label="Non_Manipuri")
        train = pd.concat([train, hn_lab[(hn_lab["hn_fold"] != k) & (hn_lab["hn_fold"] != v)]])
        val = pd.concat([val, hn_lab[hn_lab["hn_fold"] == v]])
        hn = hn[hn["hn_fold"] == k]          # only unseen imitations are scored
    if cfg.max_train_images:
        n_per = max(2, cfg.max_train_images // len(CLASSES))
        train = pd.concat([g.sample(min(len(g), n_per), random_state=cfg.seed) for _, g in train.groupby("label")])
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), hn.reset_index(drop=True)


# --------------------------------------------------------------------------------------- data
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_transforms(img_size: int, train: bool):
    from torchvision import transforms as T
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.75, 1.333)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(0.2, 0.2, 0.1, 0.02),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    return T.Compose([
        T.Resize(int(img_size * 1.143)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def load_rgb(path: str, max_side: int = 640) -> Image.Image:
    im = Image.open(path)
    im.draft("RGB", (max_side, max_side))          # fast reduced decode for big JPEGs
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((max_side, max_side))
    return im


class ImageDF(Dataset):
    def __init__(self, df: pd.DataFrame, tfm, image_fn=None):
        self.paths = df["path"].tolist()
        self.ids = df["image_id"].tolist()
        self.y = [CLASSES.index(l) if l in CLASSES else -1 for l in df["label"]]
        self.tfm = tfm
        self.image_fn = image_fn   # optional PIL->PIL transform (e.g. background removal, centre patch)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = load_rgb(self.paths[i])
        if self.image_fn is not None:
            im = self.image_fn(im, self.ids[i])
        return self.tfm(im), self.y[i]


# --------------------------------------------------------------------------------------- masks
GREY = (124, 116, 104)


def compute_mask(im: Image.Image, method: str = "rembg") -> np.ndarray:
    """Boolean foreground (textile) mask. rembg/U2-Net on Colab; OpenCV GrabCut as CPU fallback."""
    if method == "rembg":
        from rembg import remove, new_session
        global _REMBG
        if "_REMBG" not in globals():
            _REMBG = new_session("u2net", providers=["CPUExecutionProvider"])   # GPU provider breaks with newer cuDNN
        return np.array(remove(im, session=_REMBG, only_mask=True)) > 127
    import cv2
    small = im.copy(); small.thumbnail((320, 320))
    a = np.array(small)[:, :, ::-1].copy(); h, w = a.shape[:2]
    m = np.zeros((h, w), np.uint8); r = (int(w * .08), int(h * .08), int(w * .84), int(h * .84))
    cv2.grabCut(a, m, r, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
    mk = ((m == 1) | (m == 3)).astype(np.uint8) * 255
    return np.array(Image.fromarray(mk).resize(im.size, Image.NEAREST)) > 127


def ensure_masks(df: pd.DataFrame, mask_dir: str, method: str = "rembg", log=print) -> None:
    """Compute and cache the mask of every image in df (skips cached ones)."""
    os.makedirs(mask_dir, exist_ok=True)
    todo = [r for r in df.itertuples() if not os.path.exists(os.path.join(mask_dir, f"{r.image_id}.png"))]
    log(f"masks: {len(df) - len(todo)} cached, computing {len(todo)} with {method}")
    for i, r in enumerate(todo):
        mk = compute_mask(load_rgb(r.path), method)
        Image.fromarray(mk.astype(np.uint8) * 255).save(os.path.join(mask_dir, f"{r.image_id}.png"))
        if (i + 1) % 200 == 0:
            log(f"  {i + 1}/{len(todo)}")


def load_mask(mask_dir: str, iid: str, size) -> np.ndarray:
    """Mask resized to `size`; if segmentation failed (<5 % foreground) the whole image counts as textile."""
    mk = np.array(Image.open(os.path.join(mask_dir, f"{iid}.png")).convert("L").resize(size, Image.NEAREST)) > 127
    return mk if mk.mean() >= 0.05 else np.ones_like(mk)


def foreground_only(mask_dir: str):
    def fn(im, iid):
        a = np.array(im); a[~load_mask(mask_dir, iid, im.size)] = GREY
        return Image.fromarray(a)
    return fn


# --------------------------------------------------------------------------------------- textile variants
class SourceErase:
    """Random re-compression, down/up-scaling and blur: removes JPEG/resolution cues that tell online
    images from own phone photos (applied to training images only)."""
    def __call__(self, im: Image.Image) -> Image.Image:
        w, h = im.size
        if random.random() < 0.5:
            s = random.uniform(0.35, 1.0)
            im = im.resize((max(16, int(w * s)), max(16, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        if random.random() < 0.3:
            im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.2)))
        if random.random() < 0.7:
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=random.randint(30, 90)); buf.seek(0)
            im = Image.open(buf).convert("RGB")
        return im


class PatchDF(Dataset):
    """Texture patches from inside the textile mask, at high resolution.
    train: one random patch (side 30-55 % of the short image side) centred on a textile pixel;
    eval:  3x3 grid of patches (side 40 %) over the textile bounding box -> tensor [9, 3, H, W]."""
    def __init__(self, df, cfg: CFG, train: bool):
        from torchvision import transforms as T
        self.paths, self.ids = df["path"].tolist(), df["image_id"].tolist()
        self.y = [CLASSES.index(l) if l in CLASSES else -1 for l in df["label"]]
        self.cfg, self.train = cfg, train
        s = cfg.img_size
        self.t_train = T.Compose([T.Resize((s, s)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                                  T.ColorJitter(0.15, 0.15, 0.05, 0.01), T.ToTensor(), T.Normalize(MEAN, STD)])
        self.t_eval = T.Compose([T.Resize((s, s)), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    @staticmethod
    def _crop(im, cx, cy, side):
        w, h = im.size
        x0 = int(min(max(cx - side // 2, 0), max(w - side, 0))); y0 = int(min(max(cy - side // 2, 0), max(h - side, 0)))
        return im.crop((x0, y0, x0 + side, y0 + side))

    def __getitem__(self, i):
        im = load_rgb(self.paths[i], self.cfg.patch_max_side)
        mk = load_mask(self.cfg.mask_dir, self.ids[i], im.size)
        w, h = im.size; ys, xs = np.nonzero(mk)
        if self.train:
            side = int(min(w, h) * random.uniform(0.30, 0.55))
            j = random.randrange(len(xs))
            return self.t_train(self._crop(im, xs[j], ys[j], side)), self.y[i]
        side = int(min(w, h) * 0.40)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        crops = [self._crop(im, cx, cy, side) for cy in np.linspace(y0, y1, 5)[1:4] for cx in np.linspace(x0, x1, 5)[1:4]]
        return torch.stack([self.t_eval(c) for c in crops]), self.y[i]


def make_loader(df, cfg: CFG, train: bool, image_fn=None, name: str = ""):
    """name selects the textile variant (see module docstring); image_fn is an optional PIL->PIL hook."""
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    v = variant(name)
    if v == "patch":
        ds = PatchDF(df, cfg, train)
    else:
        tfm = build_transforms(cfg.img_size, train)
        if v == "srcaug" and train:
            from torchvision import transforms as T
            tfm = T.Compose([SourceErase(), tfm])
        if v == "fgonly":
            fg = foreground_only(cfg.mask_dir)
            image_fn = fg if image_fn is None else (lambda im, iid, f=image_fn: f(fg(im, iid), iid))
        ds = ImageDF(df, tfm, image_fn)
    return DataLoader(
        ds,
        batch_size=cfg.batch_size, shuffle=train, num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(), drop_last=False, generator=g,
        worker_init_fn=lambda w: np.random.seed(cfg.seed + w),
    )


# --------------------------------------------------------------------------------------- models
class ScratchCNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name: str, n_classes: int = len(CLASSES), pretrained: bool = True) -> nn.Module:
    import timm
    name = backbone(name)
    if name == "cnn_scratch":
        return ScratchCNN(n_classes)
    m = timm.create_model(MODELS[name], pretrained=pretrained, num_classes=n_classes,
                          **({"img_size": 224} if name == "dinov2_probe" else {}))
    if name == "dinov2_probe":
        for p in m.parameters():
            p.requires_grad = False
        for p in m.get_classifier().parameters():
            p.requires_grad = True
    return m


def gradcam_target_layer(model: nn.Module, name: str):
    """Layer used for Grad-CAM in notebook 03."""
    name = backbone(name)
    if name.startswith("convnext"):
        return model.stages[-1]
    if name.startswith("resnet") or name == "smoke_tiny":
        return model.layer4
    if name.startswith("efficientnet"):
        return model.conv_head
    if name == "cnn_scratch":
        return model.features[-1]
    return model.blocks[-1].norm1      # ViT / DINOv2 (use reshape_transform)


def vit_reshape_transform(t, h=14, w=14):
    t = t[:, -h * w:, :].reshape(t.size(0), h, w, t.size(2))
    return t.permute(0, 3, 1, 2)


# --------------------------------------------------------------------------------------- train / predict
def class_weights(train_df) -> torch.Tensor:
    counts = train_df["label"].value_counts().reindex(CLASSES).fillna(0).values.astype(float)
    w = counts.sum() / (len(CLASSES) * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict_logits(model, loader) -> tuple[np.ndarray, np.ndarray]:
    dev = device()
    model.eval().to(dev)
    out, ys = [], []
    for x, y in loader:
        x = x.to(dev, non_blocking=True)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            if x.dim() == 5:                       # [B, K patches, 3, H, W] -> mean logit over patches
                b, k = x.shape[:2]
                lg = model(x.flatten(0, 1)).float().view(b, k, -1).mean(1)
            else:
                lg = model(x).float()
        out.append(lg.cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def train_fold(name: str, train_df, val_df, cfg: CFG, log=print):
    """Train one model on one fold; keep the checkpoint with the best validation macro-F1."""
    from sklearn.metrics import f1_score
    seed_everything(cfg.seed)
    dev = device()
    model = build_model(name).to(dev)
    probe = backbone(name) in ("dinov2_probe", "cnn_scratch")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr_head if probe else cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
    weight = class_weights(train_df).to(dev) if cfg.class_weighted_loss else None
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler(enabled=cfg.amp and dev.type == "cuda")
    tl, vl = make_loader(train_df, cfg, True, name=name), make_loader(val_df, cfg, False, name=name)

    best, best_state, history, bad = -1.0, None, [], 0
    for ep in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, enabled=cfg.amp and dev.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        logits, yv = predict_logits(model, vl)
        val_loss = F.cross_entropy(torch.tensor(logits), torch.tensor(yv)).item()
        f1 = f1_score(yv, logits.argmax(1), average="macro", labels=list(range(len(CLASSES))), zero_division=0)
        history.append(dict(epoch=ep, train_loss=tot / max(n, 1), val_loss=val_loss, val_macro_f1=f1,
                            seconds=round(time.time() - t0, 1)))
        log(f"  ep {ep:02d} train_loss {tot / max(n, 1):.4f} val_loss {val_loss:.4f} val_F1 {f1:.4f} ({time.time() - t0:.0f}s)")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if cfg.patience and bad >= cfg.patience:
                log("  early stop")
                break
    if cfg.extra.get("select") != "last":      # "last": keep the final epoch, so validation data is free for calibration only
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def run_cv(name: str, df: pd.DataFrame, cfg: CFG, log=print, save_ckpt: bool = True) -> str:
    """Run k-fold CV for one model; saves logits per fold. Resumes: finished folds are skipped."""
    out = os.path.join(cfg.out_dir, f"protocol{cfg.protocol}", name)
    os.makedirs(out, exist_ok=True)
    if variant(name) in ("fgonly", "patch"):
        assert cfg.mask_dir, f"{name} needs cfg.mask_dir (run B.ensure_masks first)"
    json.dump(asdict(cfg), open(os.path.join(out, "cfg.json"), "w"), indent=1, default=str)
    for k in cfg.folds:
        f = os.path.join(out, f"fold{k}.npz")
        if os.path.exists(f):
            log(f"[{name}] fold {k} already done, skipping")
            continue
        tr, va, te, hn = split_for_fold(df, k, cfg)
        log(f"[{name}] fold {k}: train {len(tr)} | val {len(va)} | test {len(te)} | hard-neg {len(hn)}")
        model, hist = train_fold(name, tr, va, cfg, log)
        lv, yv = predict_logits(model, make_loader(va, cfg, False, name=name))
        lt, yt = predict_logits(model, make_loader(te, cfg, False, name=name))
        lh, _ = predict_logits(model, make_loader(hn, cfg, False, name=name)) if len(hn) else (np.zeros((0, len(CLASSES))), None)
        np.savez_compressed(f, val_logits=lv, val_y=yv, val_ids=va["image_id"].values,
                            test_logits=lt, test_y=yt, test_ids=te["image_id"].values,
                            hn_logits=lh, hn_ids=hn["image_id"].values if len(hn) else np.array([]))
        hist.to_csv(os.path.join(out, f"history_fold{k}.csv"), index=False)
        if save_ckpt:
            torch.save(model.state_dict(), os.path.join(out, f"model_fold{k}.pt"))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------------------- metrics
def softmax(z, T: float = 1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece_score(probs, y, n_bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def classification_metrics(logits, y, T: float = 1.0) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support
    p = softmax(logits, T)
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="macro",
                                                    labels=list(range(len(CLASSES))), zero_division=0)
    onehot = np.eye(len(CLASSES))[y]
    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
    return dict(
        accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
        macro_precision=pr, macro_recall=rc, macro_f1=f1,
        nll=nll, ece=ece_score(p, y), brier=float(((p - onehot) ** 2).sum(1).mean()),
        rmse=float(np.sqrt(((p - onehot) ** 2).mean())),
        binary_accuracy=float(((pred != NON_MANIPURI) == (y != NON_MANIPURI)).mean()),
        non_manipuri_false_accept=float((pred[y == NON_MANIPURI] != NON_MANIPURI).mean()) if (y == NON_MANIPURI).any() else np.nan,
        manipuri_false_reject=float((pred[y != NON_MANIPURI] == NON_MANIPURI).mean()) if (y != NON_MANIPURI).any() else np.nan,
        n=int(len(y)),
    )


def fit_temperature(logits, y) -> float:
    """Temperature scaling (Guo et al., 2017) fitted on validation logits."""
    lt = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(y)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lt / log_t.exp(), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp().item())


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load_cv(out_dir: str, protocol: str, name: str, folds=(0, 1, 2, 3, 4)):
    """Load saved fold logits for one model. Returns dict of lists per fold."""
    base = os.path.join(out_dir, f"protocol{protocol}", name)
    res = []
    for k in folds:
        f = os.path.join(base, f"fold{k}.npz")
        if os.path.exists(f):
            d = dict(np.load(f, allow_pickle=True))
            d["fold"] = k
            res.append(d)
    return res


def hard_negative_scores(fold_results, T_per_fold=None) -> pd.DataFrame:
    """One row per (imitation, fold model) with the full probability vector (columns p_<class>)."""
    rows = []
    for i, d in enumerate(fold_results):
        if len(d["hn_ids"]) == 0:
            continue
        T = T_per_fold[i] if T_per_fold else 1.0
        p = softmax(d["hn_logits"], T)
        for iid, pi in zip(d["hn_ids"], p):
            r = dict(image_id=iid, fold=d["fold"], pred=CLASSES[int(pi.argmax())])
            r.update({f"p_{c}": float(v) for c, v in zip(CLASSES, pi)})
            rows.append(r)
    return pd.DataFrame(rows)


def imitation_decisions(h: pd.DataFrame) -> pd.DataFrame:
    """Average each imitation's probabilities over the fold models that scored it, then take the argmax.
    accepted = predicted as any Manipuri category (i.e. not Non_Manipuri)."""
    pcols = [f"p_{c}" for c in CLASSES]
    agg = h.groupby("image_id")[pcols].mean()
    agg["pred"] = [CLASSES[i] for i in agg[pcols].values.argmax(1)]
    agg["accepted"] = agg["pred"] != "Non_Manipuri"
    return agg


def imitation_report(folds, df: pd.DataFrame):
    """Hard-negative screening summary for one model (temperature-scaled per fold).
    FAR = share of imitations predicted as a Manipuri class; AUROC of 1 - p(Non_Manipuri) for real Manipuri
    test images vs imitations, overall and source-matched (real images that are also online)."""
    from sklearn.metrics import roc_auc_score
    if not folds or all(len(d["hn_ids"]) == 0 for d in folds):
        return None, None
    Ts = [fit_temperature(d["val_logits"], d["val_y"]) for d in folds]
    dec = imitation_decisions(hard_negative_scores(folds, Ts))
    k, n = int(dec.accepted.sum()), len(dec)
    lo, hi = wilson(k, n)
    msk = [d["test_y"] != NON_MANIPURI for d in folds]
    pm = np.concatenate([softmax(d["test_logits"], T)[m] for d, T, m in zip(folds, Ts, msk)])
    ids = np.concatenate([d["test_ids"][m] for d, m in zip(folds, msk)])
    s_real, s_fake = 1 - pm[:, NON_MANIPURI], 1 - dec["p_Non_Manipuri"].values
    auc = lambda a, b: roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]) if len(a) and len(b) else np.nan
    online = (df.set_index("image_id").loc[ids, "origin"] == "online").values
    # like-for-like: one model scores both genuine and imitation images (FAR above averages the fold models)
    single = []
    for d, T in zip(folds, Ts):
        if len(d["hn_ids"]) == 0:
            continue
        p, h = softmax(d["test_logits"], T), softmax(d["hn_logits"], T)
        g = d["test_y"] != NON_MANIPURI
        on = (df.set_index("image_id").loc[d["test_ids"], "origin"] == "online").values
        single.append(((h.argmax(1) != NON_MANIPURI).mean(), (p[~g].argmax(1) != NON_MANIPURI).mean(),
                       auc(1 - p[g, NON_MANIPURI], 1 - h[:, NON_MANIPURI]),
                       auc(1 - p[g & on, NON_MANIPURI], 1 - h[:, NON_MANIPURI])))
    ms = [f"{np.mean(c):.4f} ± {np.std(c, ddof=1) if len(c) > 1 else 0:.4f}" for c in zip(*single)]
    return dict(n_imitations=n, FAR_single=ms[0], FAR_other_textiles_single=ms[1], AUROC_single=ms[2],
                AUROC_same_source_single=ms[3], false_accepts=k, FAR=k / n, FAR_95CI=f"[{lo:.3f}, {hi:.3f}]",
                AUROC_real_vs_imitation=auc(s_real, s_fake), AUROC_same_source=auc(s_real[online], s_fake),
                n_real_online=int(online.sum()),
                accepted_as={c: int(v) for c, v in dec[dec.accepted].pred.value_counts().items()}), dec
