# External Test Data Requirements

**Purpose:** Build an evaluation set that measures E0 and future E1 chicken detector performance on data neither model has seen during training, tuning, or selection.

## Independence requirements

The existing GEL Broiler Chicken v9 dataset cannot supply the independent test set. E0 was trained from that dataset, while its train/validation/test partitions have cross-split camera/date groups and an exact train/test duplicate. A regrouped subset of those same images remains exposed to E0 and is not an independent E0 test.

Collect new original recordings with documented chain of custody. At minimum:

- Use farms/houses and physical cameras not represented in the GEL source footage or E0 training inputs. Prefer at least **3 independent farms**, with at least **2 houses/cameras per farm** where feasible. If only one site is feasible, describe the result as site-specific and do not claim broad farm generalization.
- Record camera make/model, lens, mount/height/angle, resolution, frame rate, compression, lighting, distance, house/site, flock age, recording date/time/time zone, and relevant operating conditions.
- Record consent/ownership and permitted use for model evaluation. Retain original video files privately with immutable IDs and SHA-256 checksums.
- Keep entire recording sessions, source videos, camera-days, and farm groups together. No adjacent frames or alternate crops from one source may leak between train, validation, threshold selection, and final test.
- Target normal deployment coverage: dense and sparse flocks, small/distant birds, occlusion, overlap, edge-of-frame birds, varied daylight/artificial lighting, shadows, motion blur, dirt/lens obstruction, and empty/no-bird frames. Log each condition; do not artificially balance the test without also reporting prevalence-weighted results.
- Prefer a prospective capture after E0 is frozen. If E0's complete training-source inventory cannot be established, source-independence cannot be proven merely by a new filename/date; require custodian provenance and explicitly disclose residual uncertainty.

## Sampling and test size

Use a predeclared sampling plan independent of model predictions. Sample a reproducible set of timestamps/frames from each recording, stratified by farm, house, camera, session, time/light condition, and density. Avoid selecting “interesting” frames after seeing E0 results. Deduplicate selected frames and nearby burst frames; preserve a separate dense/small-object challenge subset if useful, but report it separately from the prevalence-representative core set.

Planning floor (not a substitute for a power calculation): at least 3 farms, 6 cameras, 12 distinct recording sessions across dates, and 1,000 labeled frames, with at least 200 frames per farm and 100 distinct source groups/segments overall. Include at least 200 frames in each planned dense/sparse or lighting subgroup where that condition is naturally available. These are operational minimums; rare-condition claims need more samples. Final sample size should be increased until group-bootstrap confidence intervals for the primary metrics meet a predeclared precision target (suggested: 95% interval half-width ≤0.03 for recall and AP50 overall). Frames within the same session are correlated, so 1,000 frames do not equal 1,000 independent observations.

Freeze sampling seed, frame-selection code/version, timestamp list, extraction settings, and exclusions before model inference. If practical, keep a second untouched reserve set for later evaluation rather than repeatedly using the one external set for model iteration.

## Annotation specification: chicken detection/counting

### Unit and class

- One image is one sampled video frame at its original extracted resolution.
- Single class ID `0`: `chicken`, matching the current application and E0 detector contract. Do not encode health, injury, death, posture, or behavior in this detection label.
- Draw one tight axis-aligned box per individually visible chicken. Include partially visible birds when enough visual evidence exists to identify a distinct chicken; clip the box to image bounds. Do not draw boxes around indistinguishable merged masses.

### Visibility and ambiguity policy

Define and train annotators with a written policy before labeling. Recommended categories in the annotation sidecar (not extra YOLO classes): `fully_visible`, `partially_occluded`, `heavily_occluded`, `truncated`, `ambiguous`, `empty_scene`. Count/box a partially visible bird only if its individual instance is clearly separable. Mark ambiguous individuals for adjudication rather than inventing a box. For a bird that is visible but cannot be boxed reliably due to crowding, record an ignore region/sidecar note if the evaluation tooling supports ignore regions; otherwise exclude that frame from primary box metrics and retain it in a separately reported count/coverage analysis. Never silently treat unresolvable occlusion as a negative.

### Process and quality control

1. Train annotators on a calibration batch not used for final metrics; publish the written manual and version.
2. Annotators work blind to E0/E1 outputs and model names. At least two annotators independently label a random 10% of frames plus all flagged ambiguous/dense frames. A qualified adjudicator resolves disagreements; target box IoU≥0.75 for matched boxes and count agreement, with disagreements logged and the protocol revised if needed.
3. Review every empty-label frame and a stratified sample across sites, density, small/distant objects, and lighting. Empty means no identifiable chicken is present, not “not annotated.”
4. Validate YOLO format mechanically: exactly 5 fields per box, class 0, finite normalized center/width/height, width/height >0, and box within image bounds. Preserve richer occlusion/ignore notes in JSONL/CSV sidecars keyed by image ID.
5. Record annotator ID, timestamp, tool/version, image hash, annotation revision, adjudication status, and change reason. Keep original label revisions immutable.

## Manifest and provenance

Use `DATASET_MANIFEST_SCHEMA.md`. Every frame must identify the source video/session group, farm/house, physical camera, timestamp, split, image/label hashes, sampling method, and annotation revision. The final-test manifest must have `split=external_test` and no shared source group, image hash, or confirmed near-duplicate component with any development data. Store private location/identity details separately if needed, and use stable pseudonymous IDs in shareable manifests.

## Duplicate and overlap checks before release

- Exact duplicate: SHA-256 of original image bytes; zero cross-split hash overlap.
- Same pixels encoded differently: normalize orientation and pixel format, compare decoded-pixel hash; additionally test resized/cropped variants.
- Near duplicates: pHash plus a second measure such as SSIM or local feature matching; inspect candidate contact sheets manually. Confirm each relation and group originals, crops, augmented copies, and adjacent frames together. pHash is a candidate generator, not an automatic deletion rule.
- Source overlap: enforce no shared farm/house/camera/session/video group between development and final external test. For a broad external claim, farms should be unseen, not merely a new camera on a familiar farm.
- Annotation consistency: compare duplicate annotations after coordinate normalization and transformations; manually resolve conflict; report inter-annotator agreement.

## E0/E1 comparable evaluation

Freeze one external set version and the full file/label hashes. Run frozen E0 `.pt` and E0 `.onnx` if supported, then E1 `.pt` and verified E1 `.onnx`, over exactly the same manifest rows. Keep preprocessing at 640 RGB letterbox and fix confidence/NMS/max-detection settings; if outputs need different adapters, validate adapter parity and publish definitions. Do not use the external set to tune thresholds or choose checkpoints. Report detection P/R, AP50, AP50–95, count MAE and signed bias, dense and small-object subsets, site-level results, latency/device/provider, artifact hashes, and farm/session-clustered confidence intervals. Keep inference outputs and evaluation logs immutable and separate from training.

## Acceptance checklist

- [ ] Source provenance demonstrates independence from all known E0 training media; uncertainty documented.
- [ ] At least three farms or explicit site-specific limitation; sufficient cameras/sessions and condition coverage.
- [ ] Sampling protocol/timestamps frozen before predictions.
- [ ] Blind annotation, double-label/adjudication sample, policy, and empty-frame review complete.
- [ ] Images/labels valid; duplicate and source-group overlap checks pass.
- [ ] Manifest, labels, sampling config, and evaluator have version IDs and SHA-256 hashes.
- [ ] Neither E0 nor E1 has been tuned or selected using final-test results.
