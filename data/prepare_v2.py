"""Build the BVRB-Manipuri v2 release from the cleaned folder.

Usage:
  python -I prepare_v2.py <clean_dir> <audit_dir> <orig_download_dir> <manifest.tsv> <leit_titles.tsv> <out_dir>

clean_dir    ML_paper_dataset_clean (dataset/<class>/..., mapping.csv)
audit_dir    output of audit.py run on clean_dir/dataset (duplicate re-check incl. Hard_negative)
orig_dir     original Drive downloads (EXIF is read from these, because cropping removed it)
out_dir      BVRB-Manipuri-v2 (images/<label>/<image_id>.<ext>, metadata.csv, ...)

Images are stored with their longer side capped at MAX_SIDE px (enough for 224-448 px training,
keeps the release small); the archival full-resolution files stay in clean_dir.
"""
import sys, os, re, csv, json, hashlib, datetime, collections, shutil
import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
clean, audit, orig, manifest, leit, out = sys.argv[1:7]
MAX_SIDE = 1024
SEED = 42

FOLDER2LABEL = {
    "chakchabi_Leifanek": ("Chakchabi_Leifanek", "CHK"),
    "Fanek_Lahing": ("Fanek_Lahing", "FAN"),
    "Inafi_Wangkhei": ("Inafi_Wangkhei", "INA"),
    "Khudei_pheisom_khuttei_Eruphi": ("Khudei_Pheisom", "KHU"),
    "Leitereng_Kajenglei": ("Leitereng_Kajenglei", "LEI"),
    "Manipuri_saree": ("Manipuri_Saree", "SAR"),
    "Pollei_polei": ("Pollei_Potloi", "POL"),
    "Non-monipuri": ("Non_Manipuri", "NON"),
    "Hard_negative": ("Hard_Negative", "HNG"),
}

# ---------------------------------------------------------------- original titles + EXIF source
titles = {}
for fn in (manifest, leit):
    for line in open(fn, encoding="utf8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4: titles[p[1]] = p[3]
orig_path = {}
for c in os.listdir(orig):
    for f in os.listdir(os.path.join(orig, c)): orig_path[f.split(".")[0]] = os.path.join(orig, c, f)

mapping = {r["new_name"]: r for r in csv.DictReader(open(os.path.join(clean, "mapping.csv")))}


def exif_info(path):
    try:
        ex = Image.open(path).getexif()
    except Exception:
        return "", ""
    model = " ".join(str(ex.get(t) or "").replace("\x00", "").strip() for t in (271, 272)).strip()
    dt = str(ex.get(306) or "").replace("\x00", "").strip()
    return model, dt


def classify_source(title, model, exif_dt):
    """Return (source_type, evidence, capture_date). Only clear evidence is used; the rest is 'unconfirmed'."""
    t = title or ""
    m = re.match(r"^(\d{13})\.(jpe?g|png)$", t)
    if model:
        d = exif_dt[:10].replace(":", "-") if exif_dt else ""
        return "smartphone_capture", f"EXIF camera: {model}", d
    m2 = re.match(r"^IMG_(\d{8})_\d{6}", t)
    if m2:
        d = m2.group(1)
        return "smartphone_capture", "camera filename IMG_YYYYMMDD", f"{d[:4]}-{d[4:6]}-{d[6:]}"
    if m:
        d = datetime.datetime.fromtimestamp(int(m.group(1)) / 1000, datetime.timezone.utc).strftime("%Y-%m-%d")
        return "smartphone_capture", "camera millisecond-timestamp filename", d
    if t.startswith("_DSC") or t.startswith("DSC"):
        return "camera_capture", "camera filename DSC", ""
    if re.search(r"_n\.(jpe?g|png|webp)$", t):
        return "online", "Facebook/Instagram CDN filename (*_n.jpg)", ""
    if t.lower().startswith("screenshot") or "Facebook" in t:
        return "online", "screenshot of web/social media", ""
    if re.search(r"(_\d+x\d*\.|\.webp$|\.jfif$|^images|_720x720)", t, re.I) or re.match(r"^[0-9a-f]{24,}", t, re.I) \
            or re.match(r"^[0-9A-F]{8}-[0-9A-F]{4}-", t, re.I):
        return "online", "web/shop filename pattern", ""
    if "WhatsApp" in t:
        return "unconfirmed", "WhatsApp-shared photo (contributor phone?)", ""
    return "unconfirmed", "no reliable evidence in filename/EXIF", ""


# ---------------------------------------------------------------- duplicates (re-check incl. Hard_negative)
dups = list(csv.DictReader(open(os.path.join(audit, "duplicates.csv")))) if os.path.getsize(os.path.join(audit, "duplicates.csv")) > 10 else []
inv = list(csv.DictReader(open(os.path.join(audit, "inventory.csv"))))
rel = lambda p: os.path.relpath(p, os.path.join(clean, "dataset")) if os.path.isabs(p) else "/".join(p.split("/")[-2:])
drop, dup_log = set(), []
cl = collections.defaultdict(list)
for d in dups: cl[d["cluster"]].append(d)
for cid, mem in cl.items():
    classes = {m["cls"] for m in mem}
    if len(classes) > 1:
        # cross-class duplicate: same picture under two labels. Hard-negative copies of a labelled
        # Manipuri/Non-Manipuri image are dropped from the hard-negative set (keep the reviewed label);
        # any other conflict drops all copies (cannot decide automatically).
        non_hn = [m for m in mem if m["cls"] != "Hard_negative"]
        if len({m["cls"] for m in non_hn}) == 1:
            keep = max(non_hn, key=lambda m: int(m["w"]) * int(m["h"]))
            for m in mem:
                if m is not keep:
                    drop.add(rel(m["path"])); dup_log.append((rel(m["path"]), "cross-class duplicate of " + rel(keep["path"])))
        else:
            for m in mem:
                drop.add(rel(m["path"])); dup_log.append((rel(m["path"]), "label conflict across classes " + "|".join(sorted(classes))))
    else:
        for m in mem:
            if m["action"] == "remove":
                drop.add(rel(m["path"])); dup_log.append((rel(m["path"]), "duplicate within class (phash dist %s)" % m["phash_dist"]))

group_of = {}
for r in inv:
    group_of[r["class"] + "/" + r["drive_title"]] = r["group"]

# ---------------------------------------------------------------- build rows
rows = []
for folder in sorted(os.listdir(os.path.join(clean, "dataset"))):
    if folder not in FOLDER2LABEL:
        print("skip unknown folder", folder); continue
    label, code = FOLDER2LABEL[folder]
    for fn in sorted(os.listdir(os.path.join(clean, "dataset", folder))):
        relp = f"{folder}/{fn}"
        if relp in drop: continue
        mp = mapping.get(relp)
        did = mp["drive_id"] if mp else ""
        title = (mp["drive_title"] if mp else fn) if not (mp and mp["drive_title"] == did) else titles.get(did, did)
        if mp and did in titles: title = titles[did]
        model, dt = exif_info(orig_path.get(did, os.path.join(clean, "dataset", relp)))
        stype, evid, cdate = classify_source(title, model, dt)
        rows.append(dict(folder=folder, src=os.path.join(clean, "dataset", relp), label=label, code=code,
                         original_filename=title, drive_id=did, source_type=stype, source_evidence=evid,
                         capture_device=model, capture_date=cdate, group_raw=group_of.get(relp, "solo_" + relp),
                         letterbox_cropped=(mp or {}).get("letterbox_cropped", "no")))

# ---------------------------------------------------------------- ids, copy/resize, hashes
os.makedirs(out, exist_ok=True)
cnt = collections.Counter()
for r in rows:
    cnt[r["code"]] += 1
    r["image_id"] = "BVRB-%s-%04d" % (r["code"], cnt[r["code"]])
    im = ImageOps.exif_transpose(Image.open(r["src"]))
    fmt = (im.format or Image.open(r["src"]).format or "JPEG").upper()
    im = im.convert("RGB")
    r["orig_width"], r["orig_height"] = im.size
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    ext = "png" if fmt == "PNG" else "jpg"
    dst = os.path.join("images", r["label"], r["image_id"] + "." + ext)
    os.makedirs(os.path.join(out, "images", r["label"]), exist_ok=True)
    im.save(os.path.join(out, dst), **({"quality": 95} if ext == "jpg" else {"optimize": True}))
    r["file"], r["width"], r["height"] = dst, im.size[0], im.size[1]
    r["sha256"] = hashlib.sha256(open(os.path.join(out, dst), "rb").read()).hexdigest()

# final exact-hash safety check on the written files
seen = {}
for r in rows:
    assert r["sha256"] not in seen, f"exact duplicate survived: {r['image_id']} == {seen[r['sha256']]}"
    seen[r["sha256"]] = r["image_id"]

# ---------------------------------------------------------------- groups and folds
gid = {}
for r in rows:
    g = r["group_raw"]
    gid.setdefault(g, "G%04d" % (len(gid) + 1))
    r["group_id"] = gid[g]

from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
lab = [r for r in rows if r["label"] != "Hard_Negative"]
hn = [r for r in rows if r["label"] == "Hard_Negative"]
sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for k, (_, te) in enumerate(sgk.split(np.zeros(len(lab)), [r["label"] for r in lab], [r["group_id"] for r in lab])):
    for i in te: lab[i]["fold"] = k
for r in hn: r["fold"] = -1
if hn:
    gk = GroupKFold(n_splits=5)
    for k, (_, te) in enumerate(gk.split(np.zeros(len(hn)), groups=[r["group_id"] for r in hn])):
        for i in te: hn[i]["hn_fold"] = k
    # an imitation that shares a similarity group with labelled images follows that group's fold,
    # so protocol B never has one group on both sides of the train/test boundary
    gfold = {r["group_id"]: r["fold"] for r in lab}
    for r in hn:
        if r["group_id"] in gfold:
            r["hn_fold"] = gfold[r["group_id"]]
for r in lab: r["hn_fold"] = -1
for r in rows:
    r["is_manipuri"] = int(r["label"] not in ("Non_Manipuri", "Hard_Negative"))
    r["role"] = "hard_negative_test" if r["label"] == "Hard_Negative" else "labelled"
    r["location"] = ""          # to be filled from sources_to_confirm.csv (home / Sylhet market / Komolganj / online)

cols = ["image_id", "file", "label", "is_manipuri", "role", "fold", "hn_fold", "group_id", "source_type",
        "source_evidence", "capture_device", "capture_date", "location", "original_filename", "drive_id",
        "width", "height", "orig_width", "orig_height", "letterbox_cropped", "sha256"]
with open(os.path.join(out, "metadata.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

with open(os.path.join(out, "removed_in_v2_recheck.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file_in_clean_folder", "reason"]); w.writerows(sorted(dup_log))

# capture sessions to confirm: smartphone captures grouped by (date, device) + every unconfirmed image
sess = collections.defaultdict(list)
for r in rows:
    if r["source_type"] in ("smartphone_capture", "camera_capture", "unconfirmed"):
        key = (r["source_type"], r["capture_date"] or "no-date", r["capture_device"] or "unknown device", r["label"])
        sess[key].append(r["image_id"])
with open(os.path.join(out, "sources_to_confirm.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["session", "source_type_detected", "capture_date", "device", "label", "n_images", "example_ids",
                "location (fill: home_smartphone / sylhet_market / komolganj / family_collection / online)"])
    for i, (k, ids) in enumerate(sorted(sess.items())):
        w.writerow(["S%02d" % (i + 1), k[0], k[1], k[2], k[3], len(ids), " ".join(ids[:6]) + (" ..." if len(ids) > 6 else ""), ""])

summ = dict(
    total=len(rows), labelled=len(lab), hard_negatives=len(hn), removed_in_recheck=len(dup_log),
    per_label=dict(collections.Counter(r["label"] for r in rows)),
    per_fold={k: dict(collections.Counter(r["label"] for r in lab if r["fold"] == k)) for k in range(5)},
    source_type={f"{a}|{b}": n for (a, b), n in collections.Counter((r["label"], r["source_type"]) for r in rows).most_common()},
    groups=len(gid), sessions_to_confirm=len(sess),
)
json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in summ.items() if k != "source_type"}, indent=1, default=str))
print("source types:", collections.Counter(r["source_type"] for r in rows))
