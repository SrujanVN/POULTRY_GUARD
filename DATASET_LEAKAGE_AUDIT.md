# GEL Broiler Chicken Dataset Leakage Audit

**Inspection date:** 2026-11-20  
**Dataset:** `datasets/broiler-chicken-hh3fw/` (Roboflow GEL Broiler Chicken v9)  
**Method:** read-only checks of image files, YOLO labels, filename metadata, SHA-256, and 64-bit DCT perceptual hashes. No image, label, or split file was changed.

## Executive finding

The existing `test` split is **not independent** of `train` based on the available files. One image is byte-for-byte identical across train and test under different filenames. Its two label files both contain nine boxes but disagree; the minimum best-match box IoU is about 0.549. In addition, filenames encode date and camera; grouping by that key shows 158 date-camera groups shared between train and test. This is a material leakage/annotation-consistency issue. E0 test metrics are provisional and must not be treated as independent generalization results.

The dataset README states that three augmented versions were created per source image, but the checked-in export contains no augmentation-parent manifest. Source lineage cannot be reconstructed reliably from the export alone. A DCT pHash search also produced many possible cross-split lookalikes; those are candidates, not all confirmed duplicates, because dense broiler scenes have repetitive visual structure.

## Dataset inventory

`datasets/broiler-chicken-hh3fw/README.dataset.txt` and `README.roboflow.txt` identify GEL Broiler Chicken v9, Roboflow, license CC BY 4.0, and chicken-counting use. The `README.roboflow.txt` says auto-orientation/EXIF stripping, resize/stretch to 1280×1280, and three augmented versions per source image. Its augmentation bullet list is blank in this export.

| Split | Images decoded | Label files | Boxes | Class IDs |
|---|---:|---:|---:|---|
| `train` | 1,819 | 1,819 | 61,567 | 0 only |
| `valid` | 520 | 520 | 16,719 | 0 only |
| `test` | 259 | 259 | 9,277 | 0 only |
| **Total** | **2,598** | **2,598** | **87,563** | **0: chicken** |

All 2,598 images decoded successfully and were exactly 1280×1280 (aspect ratio 1.0). Image file sizes ranged from 32,724 to 326,038 bytes. The existing `data.yaml` uses relative split paths; `data_fixed.yaml` points to `D:/Reem-Oman's-Project/...` and is not portable to Kaggle.

## Exact duplicate image check

Images were SHA-256 hashed as stored on disk. Exactly **one duplicate pair** was found, crossing train and test:

```text
train/images/rpi_20240513_0845_cam_1_secs_06_jpg.rf.f3197c171f50e78cd6f4378f6c93d853.jpg
test/images/rpicam_1_240513084506_jpg.rf.0df14b2a0e082f0ec6dd2275f13023e5.jpg
```

The byte hashes match exactly although the filenames/encoded source IDs differ. Their labels are not identical:

```text
train/labels/rpi_20240513_0845_cam_1_secs_06_jpg.rf.f3197c171f50e78cd6f4378f6c93d853.txt
test/labels/rpicam_1_240513084506_jpg.rf.0df14b2a0e082f0ec6dd2275f13023e5.txt
```

Each label file has nine rows, but their normalized boxes differ. Comparing each train box to its best test-box IoU gives approximate values `0.855, 0.865, 0.813, 0.922, 0.879, 0.857, 0.768, 0.549, 0.821`. This is direct evidence of inconsistent annotation for the same pixels, including one weakly aligned object. It is more serious than simple test leakage because the duplicated evaluation example has conflicting ground truth.

No identical-byte duplicate within a single split was found. No repeated filename source stem before the `.rf.<hash>` suffix was found; the exact duplicate uses an alternate naming convention, demonstrating that filename-stem deduplication alone is insufficient.

## Perceptual similarity candidates

Method: grayscale image resized to 32×32; OpenCV DCT; low-frequency 8×8 coefficients thresholded by the median of non-DC coefficients; 64-bit pHash; Hamming distance used as the similarity measure. All image pairs were compared.

| Threshold | All candidate pairs | Candidate pairs crossing splits |
|---|---:|---:|
| pHash distance ≤4 | 405 | 171: train-valid 107, train-test 56, valid-test 8 |
| pHash distance ≤8 | 2,212 | 930: train-valid 588, train-test 278, valid-test 64 |

The ≤4 candidates are strong review candidates, not confirmed exact duplicates. The ≤8 set is broad and likely contains same-camera/same-house scenes with similar flock layouts. No SSIM/feature-matching/manual contact-sheet review was performed, so do not remove all these candidates automatically. The SHA-256 duplicate above is confirmed independently of perceptual hash.

## Source-group overlap from filenames

Most filenames follow a form like `rpi_YYYYMMDD_HHMM_cam_<id>_secs_...`; the exact duplicate's alternate `rpicam_...` name was parsed to the same date/camera group. Grouping by **recording date + camera ID** is a conservative proxy for source provenance, not a proven original-image ID. The export has no farm/house/video/source-parent manifest.

| Split | Unique date-camera groups |
|---|---:|
| Train | 370 |
| Validation | 255 |
| Test | 166 |
| Union | 398 |

Shared groups:

| Split pair | Shared date-camera groups |
|---|---:|
| Train / validation | 231 |
| Train / test | 158 |
| Validation / test | 129 |

There are 268 groups present in more than one split. Thus **158 of 166 test date-camera groups overlap train** and **129 overlap validation**. These overlaps may include different capture times within one day/camera, so they are not proof that every image pair is a duplicate. They are sufficient to reject the claim that this split guarantees source-independent evaluation. The readme's augmentation statement plus missing parent IDs adds unresolved lineage risk.

## Label and bounding-box validation

Checks run over every image and label file:

- All image/label pairs matched by stem; no orphan label files.
- All nonempty rows had five numeric fields in YOLO format; all class IDs were 0.
- All coordinates were finite and normalized; width/height were positive; boxes stayed within image bounds within a `1e-6` tolerance.
- No exact duplicate box rows in an image were found.
- Empty label files: train 93, validation 28, test 10 (131 total). These may represent legitimate empty scenes, but the dataset does not explain them. Visually verify a sample and confirm labeling policy before using them as negative examples.
- The confirmed duplicate image has differing label coordinates as detailed above.

No other malformed rows, unknown class IDs, invalid image decodes, out-of-bounds boxes, or duplicate rows were found by these checks. This is mechanical validation; it does not prove that every chicken is annotated or every box is visually accurate.

## Split recommendation

1. Obtain source media/Roboflow lineage if possible: original asset ID, augmentation parent ID, farm/house, physical camera, recording session/video, and frame timestamp.
2. Build connected groups joining identical SHA-256 images, verified near-duplicate augmentation families, and frames from the same source video/session. Keep all members in one split.
3. Use a group-stratified train/validation split for E1 (for example, target 80/20 by source group, then tune percentages for class/density coverage). Do not stratify individual images when correlated frames or augmented copies exist.
4. For a trustworthy E0-versus-E1 test, collect a fresh test set from unseen farms/cameras/videos and label it independently. The current test has group overlaps with the training split and one exact duplicate, so regrouping the bundled dataset alone cannot guarantee an untouched test for the existing E0 checkpoint.
5. If original grouping cannot be established, retain a cautious group proxy using date-camera plus pHash/verified duplicate components, document exclusions, and still collect external test data. Do not claim cross-farm/generalization performance.

## Non-destructive audit status

No source image, label, YAML, or model file was edited. The audit produced these findings for planning only; no cleaned split or dataset copy was generated.
