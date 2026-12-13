# Dataset Manifest Schema

Use one row per image/label pair. Keep original source files immutable. Paths may be relative to a declared dataset root; never put API keys, credentials, or personally identifying farm details in a public manifest. Use pseudonymous site IDs and retain any re-identification mapping under access control.

## Required columns

| Field | Type | Required | Meaning / validation |
|---|---|---:|---|
| `image_id` | string | yes | Stable unique ID for this exact exported frame/image. Do not derive solely from basename. |
| `image_path` | string | yes | Relative path from `dataset_root` to the image file. Preserve original path where possible. |
| `label_path` | string or null | yes | Relative path to YOLO label; null only if an explicit, reviewed empty annotation is represented via `annotation_status=empty`. |
| `image_sha256` | 64-char hex | yes | Hash of stored image bytes. |
| `label_sha256` | 64-char hex or null | yes | Hash of exact label bytes; null only when there is no label file and empty status is explicit. |
| `source_group_id` | string | yes | Leakage-control group; same original/video/session/augmentation family shares one ID. Use a pseudonymous stable value. |
| `source_group_basis` | enum | yes | `source_video`, `recording_session`, `augmentation_parent`, `roboflow_parent`, `date_camera_proxy`, `unknown`, or documented combination. |
| `camera_id` | string or null | yes | Stable pseudonymous physical-camera ID, not a filename fragment unless marked proxy. |
| `recording_date` | date or null | yes | ISO-8601 `YYYY-MM-DD` in local capture date. Do not fabricate if unknown. |
| `captured_at` | datetime or null | no | ISO-8601 timestamp with timezone, e.g. `2026-05-04T12:30:15+05:30`. |
| `split` | enum | yes | `train`, `validation`, `external_test`, or `quarantine`. Never reuse existing `test` to imply independence. |
| `provenance` | string | yes | Human-readable source/export record, e.g. `Roboflow gel/broiler-chicken-hh3fw v9` or `farm-B/session-03/camera-02`. |
| `annotation_status` | enum | yes | `annotated`, `empty`, `needs_review`, `adjudicated`, `ignore_only`, or `unlabeled`. |
| `annotation_version` | string or null | yes | Version of annotation policy/revision; required for labeled data. |

## Recommended audit columns

| Field | Type | Purpose |
|---|---|---|
| `source_video_id` | string/null | Stable pseudonymous original video identifier. |
| `farm_id`, `house_id` | string/null | Site grouping for external generalization analysis. |
| `roboflow_project` / `roboflow_version` | string/null | Export identity; e.g. `gel/broiler-chicken-hh3fw`, `9`. |
| `roboflow_image_id` | string/null | Original image asset identifier if recovered from authorized metadata. |
| `parent_image_id` | string/null | Original source/augmentation parent ID, if verified. |
| `augmentation_id` / `augmentation_recipe` | string/null | Transformation record, if applicable. Do not infer these from pixels. |
| `frame_index` / `frame_timestamp_ms` | integer/null | Position in source video and timestamp used for extraction. |
| `width`, `height` | integer | Decoded image dimensions. |
| `camera_model`, `fps`, `lighting`, `flock_age_days` | string/number/null | Domain metadata for stratification. |
| `sample_method`, `sample_seed` | string/null | Reproducible sampling provenance. |
| `annotation_tool`, `annotator_ids`, `adjudication_status` | string/null | Label QA trace. Do not disclose annotator personal data unnecessarily. |
| `duplicate_component_id` | string/null | Connected component after exact and visually confirmed duplicate review. |
| `phash64` | hex/null | Candidate search only; it is not a source ID or proof of duplication. |
| `exclusion_reason` | string/null | Why row was quarantined/excluded (invalid image, unresolved duplicate, ambiguous labels, etc.). |
| `notes` | string/null | Free text; avoid secrets or identifying personal data. |

## Example CSV

```csv
image_id,image_path,label_path,image_sha256,label_sha256,source_group_id,source_group_basis,camera_id,recording_date,captured_at,split,provenance,annotation_status,annotation_version,source_video_id,farm_id,house_id,roboflow_project,roboflow_version,roboflow_image_id,parent_image_id,augmentation_id,frame_index,frame_timestamp_ms,width,height,sample_method,sample_seed,duplicate_component_id,phash64,exclusion_reason
extA_cam02_20260504_f000120,external_test/images/extA_cam02_f000120.jpg,external_test/labels/extA_cam02_f000120.txt,<sha256>,<sha256>,farmA_house1_cam02_session07,recording_session,cam02,2026-05-04,2026-05-04T12:30:15+05:30,external_test,consented farmA session07,adjudicated,det-v1,video-session07,farmA,house1,,, ,,,120,4000,1920,1080,uniform-30s-v1,8124,dupcomp-001,<phash64>,
```

Replace placeholders before use. Leave unknown source metadata blank and set `source_group_basis=unknown`; never manufacture lineage. In a final independent external test, `source_group_id` must be disjoint from every development split and all known E0 training groups.

## Schema invariants

1. `image_id` is unique; `image_path` exists; image decodes; dimensions match recorded dimensions.
2. If `annotation_status` is `annotated`, `label_path` and `label_sha256` exist and all rows satisfy the declared annotation format. If `empty`, empty-scene status is reviewed and explicit; do not confuse missing labels with negatives.
3. Hashes are recomputed from source bytes when the manifest is released. A changed file creates a new manifest/version.
4. `source_group_id` is assigned using the strongest verified lineage available. For proxy/unknown IDs, record uncertainty and do not represent them as confirmed source identity.
5. No source group, exact-image hash, or confirmed duplicate component may cross train/validation or development/external-test boundaries.
6. Any changed label, adjudication, or split assignment gets a new version and audit record; preserve prior manifests and labels.
