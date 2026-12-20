# BVRB-Manipuri v2: dataset card

A fine-grained image dataset of Manipuri handloom products from Bangladesh, with a separate test set
of look-alikes: items that resemble Manipuri products but were judged not to be Manipuri.

## 1. Contents

| | Images |
|---|---:|
| Labelled images (8 classes) | 1,571 |
| Look-alike test set (`Hard_Negative`) | 85 |
| **Total** | **1,656** |
| Similarity groups (used for cross-validation) | 1,290 |

| Label (folder) | Code | Manipuri? | Images |
|---|---|---|---:|
| Chakchabi_Leifanek | CHK | yes | 202 |
| Fanek_Lahing | FAN | yes | 280 |
| Inafi_Wangkhei | INA | yes | 377 |
| Khudei_Pheisom | KHU | yes | 91 |
| Leitereng_Kajenglei | LEI | yes | 56 |
| Manipuri_Saree | SAR | yes | 130 |
| Pollei_Potloi | POL | yes | 66 |
| Non_Manipuri | NON | no (other South Asian textiles) | 369 |
| Hard_Negative | HNG | no (look-alikes; **test only**) | 85 |

Image IDs follow `BVRB-<CODE>-NNNN`, for example `BVRB-FAN-0001`. Files are stored at
`images/<Label>/<image_id>.<ext>`.

## 2. Annotation

- Labels are assigned **per folder**: every image in a folder has that folder's class.
- Three annotators who know Manipuri textiles well, one of them a shopkeeper, checked every folder and agreed on the labels. They could see the folder
  name, so this is a joint verification, not independent labelling.
- Blind check on 170 items (85 look-alikes, 85 genuine): Fleiss' kappa 0.84 (95% CI 0.77-0.90); the majority called 17 look-alikes Manipuri.
- Look-alikes may be copies or genuine textiles of other communities; the images do not tell which, so do not read
  `Hard_Negative` as "counterfeit". The annotators went by geometric patterns and motifs (close to Manipuri ones but not matching, or
  from another tradition) and a low asking price (prices not recorded).

## 3. Sources and capture

`source_type` was inferred only from evidence stored with each file. Nothing was guessed:

| source_type | Evidence | Images |
|---|---|---:|
| online | Facebook `_n.jpg` names, screenshots, web-shop filename patterns | 1,302 |
| smartphone_capture | EXIF (realme Note 60, Redmi 6A) or phone-camera filename timestamps | 189 |
| camera_capture | EXIF from a dedicated camera | 1 |
| unconfirmed | no reliable evidence | 164 |

`location` was confirmed by the collectors per capture session. Market photographs were taken in Manipuri shops at
Rikabibazar, Sylhet. Files in own-photo sessions whose names show a download (28) were set to `online`.

| Label | online | home_smartphone | sylhet_market | komolganj | family_collection | unconfirmed |
|---|---:|---:|---:|---:|---:|---:|
| Chakchabi_Leifanek | 122 | 43 | 35 | 2 | 0 | 0 |
| Fanek_Lahing | 198 | 50 | 32 | 0 | 0 | 0 |
| Inafi_Wangkhei | 377 | 0 | 0 | 0 | 0 | 0 |
| Khudei_Pheisom | 26 | 46 | 18 | 0 | 0 | 1 |
| Leitereng_Kajenglei | 38 | 0 | 0 | 0 | 17 | 1 |
| Manipuri_Saree | 130 | 0 | 0 | 0 | 0 | 0 |
| Pollei_Potloi | 53 | 0 | 0 | 13 | 0 | 0 |
| Non_Manipuri | 368 | 1 | 0 | 0 | 0 | 0 |
| Hard_Negative | 85 | 0 | 0 | 0 | 0 | 0 |
| **Total** | 1,397 | 140 | 85 | 15 | 17 | 2 |

The notebooks use `origin` (online vs own photo), derived from `location`.

**Known confound.** Source is strongly tied to class:

- Inafi, Manipuri_Saree, Pollei and Non_Manipuri are (almost) entirely online images.
- Khudei and Chakchabi contain most of the smartphone photographs.
- Most classes also have a typical backdrop (e.g. marble table, blue sheet, mannequin).

Over the labelled images, Cramér's V between class and origin (online vs own photo) is **0.56**. All 85 look-alikes
are online images, so origin alone separates them from most own-photo Manipuri images.
A classifier can therefore score well by recognising the source or background instead of the
textile. Notebook `03_shortcut_analysis.ipynb` measures this: background removal, background-only
and centre-patch tests, Grad-CAM mass on the textile, a source-prediction probe, and a cross-source
test. Report these results together with accuracy.

## 4. Cleaning

1. The original Drive folders held 1,809 images. **238** were removed as exact or near duplicates.
   Most were "Copy of …" files; for each duplicate group the highest-resolution copy with the
   original name was kept.
   - Exact duplicates: SHA-256 of the decoded pixels.
   - Near duplicates: pHash ≤ 6, dHash ≤ 10, and a mean RGB difference of 16×16 thumbnails ≤ 12.5.
     This colour guard keeps recoloured variants of one design.
2. **39** images had dark video/letterbox borders, which were cropped.
3. The 85 look-alikes were added. The whole set (1,656) was then checked again by hash and
   perceptual hash: **0** exact duplicates, **0** near duplicates, **0** images shared between classes.
4. Images were resized to a maximum side of 1,024 px (JPEG quality 95; PNG kept as PNG).
   `orig_width` and `orig_height` keep the original size.

## 5. Evaluation protocol (use this, do not re-split)

- **5-fold cross-validation by similarity group** (`fold` column, StratifiedGroupKFold, seed 42).
  Images whose pHash distance is ≤ 12 (repeated views of one scene) share a
  `group_id` and are always in the same fold. For fold *k*: test = fold *k*, validation = fold
  (*k*+1) mod 5, train = the other three.
- **Photo sessions are not kept together.** Different items photographed in one session can be in different folds.
  `07_session_disjoint.ipynb` gives stricter splits for this.
- **Protocol A (main):** look-alikes are never trained on. Each look-alike is scored by all five fold
  models. Report the false-accept rate (a look-alike predicted as any Manipuri class) with a Wilson
  95% CI, and the AUROC of real Manipuri vs look-alike.
- **Protocol B (ablation):** look-alikes are added to Non_Manipuri for training, using `hn_fold`
  (5 group folds). Each look-alike is scored only by the model that did not see it. A look-alike that
  shares a similarity group with labelled images takes that group's fold, so no group crosses the
  train/test boundary.
- Report mean ± std over folds, macro-F1, balanced accuracy, NLL, ECE, and pooled out-of-fold
  confusion matrices.

## 6. metadata.csv columns

| Column | Meaning |
|---|---|
| image_id | `BVRB-<CODE>-NNNN` |
| file | relative path of the image |
| label | class (folder) name |
| is_manipuri | 1 for the 7 Manipuri classes, 0 for Non_Manipuri and Hard_Negative |
| role | `labelled` or `hard_negative_test` |
| fold | CV fold 0–4 (labelled images); -1 for look-alikes |
| hn_fold | fold 0–4 for look-alikes (protocol B); -1 for labelled images |
| group_id | similarity group; never split across folds |
| source_type | online / smartphone_capture / camera_capture / unconfirmed |
| source_evidence | why that source_type was assigned |
| capture_device, capture_date | from EXIF, where present |
| location | home_smartphone / sylhet_market / komolganj / family_collection / online / unconfirmed |
| release | `public` (188 dated phone photographs, included here) or `restricted` (online images and images without capture evidence) |
| width, height | size of the released image |
| orig_width, orig_height | size before resizing |
| letterbox_cropped | yes if dark borders were removed |
| sha256 | SHA-256 of the released file |

## 7. Intended use and limitations

- **Intended use:** category recognition of Manipuri handloom products, and benchmarking whether
  models reject visually similar look-alikes.
- **Not intended** as a certificate of authenticity for an individual product. look-alikes are only
  85 images, from limited sources.
- The smallest classes (Leitereng 56, Pollei 66, Khudei 91) give wide confidence intervals; 28 images
  are below 224 px on the short side.
- The source/background confound (section 3) limits how far accuracy figures generalise to new
  photographs. A field test set (new phones, markets and photographers) is recommended.

## 8. Ethics, consent and licence

- The families and shop owners gave oral permission for the photographs to be taken and released.
- The team does not own the online images and cannot license them. They are in a separate restricted record, for
  non-commercial research on request. Owners can ask for removal: contact details follow after review
- Licence of own photographs, metadata and code: to be added after review
- DOI: to be added after review
