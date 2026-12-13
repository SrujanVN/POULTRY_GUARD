# PoultryGuard Architecture

## Current system (audited)

PoultryGuard is a single-process Streamlit application. The UI is in `app.py`; domain logic is split into `poultryguard/`. Streamlit session state holds user/session selections, camera state, rolling UI charts, and the simulated sensor object. The detector/pipeline is cached as a process resource. SQLite schema version 2 stores cases, veterinary action rows, and sensor readings; case review decisions and review actions commit together. Evidence, reports, and notification outbox entries are files beneath `cases/`.

```mermaid
flowchart LR
  UI[Streamlit app.py] --> CAM[OpenCV camera or uploaded media]
  CAM --> DET[YOLO PyTorch or ONNX detector]
  DET --> TRK[Supervision ByteTrack]
  TRK --> BEH[BehaviorTracker: pixel speed, immobility, isolation]
  BEH --> POST[Geometry posture proxy]
  POST --> MORT[MortalityEngine: NORMAL / ABNORMAL / SUSPECTED / REPORTED]
  MORT --> ZONE[Rectangular pixel grid]
  ZONE --> PIPE[Pipeline._open_case: suspected only]
  PIPE --> EVID[Snapshot + rolling clip + Markdown report]
  PIPE --> DB[(SQLite: cases, vet_actions)]
  UI --> REVIEW[Human case and posture review]
  REVIEW --> DB
  UI --> VET[Vet UI and mock workflow]
  VET --> DB
  VET --> OUTBOX[Local JSONL notification/booking outbox]
  UI --> SENSOR[EnvironmentSensors simulator]
  SENSOR --> DB2[(SQLite sensor_log)]
  DB --> EXPORT[Reviewed posture export + manifest]
```

## Current modules

| Module | Responsibility | Current boundary |
|---|---|---|
| `app.py` | Login, role-tab selection, sidebar configuration, camera capture, case review controls, renderers for seven tabs. | Streamlit session state is used for temporary UI state; several vet mutations still lack service-level policy. |
| `config.py` | Paths, default thresholds, case status and posture labels. | Includes an absolute external-backup fallback path. |
| `detector.py` | Ultralytics detector, label filtering, optional tiled inference, backend selection. | Defaults to chicken `.pt` if available; generic fallback path is machine-specific. |
| `detector_onnx.py` | CPU ONNX preprocessing, output decoding, NMS. | Assumes exported YOLO output layout; supports the current one-class model. |
| `pipeline.py` | Per-frame orchestration, ByteTrack, behaviour/posture/mortality, overlays, incident writing. | Clip is a short rolling pre/current buffer; case writes are not one transaction. |
| `behavior.py` | Track centroids, pixel speeds, still duration, isolation, 60-second timeline. | Temporary IDs; no world calibration, gait model, re-identification, or 30–60 minute window. |
| `mortality.py` | Rule-based suspicious state and one case per track ID. | Dead detector label bypasses temporal checks; human review is a separate DB lifecycle rather than part of this engine. |
| `posture.py` | Geometry heuristic and body-part profile; placeholder model hook. | No trained posture model is loaded or evaluated. |
| `zones.py`, `draw.py` | Rectangular grid assignment and frame overlays. | Pixel-space grid, not calibrated barn map or configurable polygons. |
| `database.py` | SQLite case, generic vet action, sensor log, and reviewed-label persistence. | Schema version 2 and review-role checks exist; role is caller-supplied, report refresh is not atomic, and full farm/user/camera/flock/appointment schema is absent. |
| `reporting.py` | Markdown case report. | Mixes inference and observation fields; no required camera ID or post-event evidence. |
| `vet.py` | Mock notification, suggested appointment slots, generic veterinary actions. | Local JSONL outbox only; no provider delivery receipts or appointment entity. |
| `sensors.py` | Simulated temperature, humidity, CO₂, NH₃ and anomaly thresholds. | No hardware provider or connection/disconnection state. |
| `auth.py` | Demo login and role-to-tab mapping. | Demo-only users with unsalted SHA-256 hashes; UI hiding is not authorization. |
| `i18n.py`, `ui.py` | English/Arabic translations, RTL, light/dark CSS. | Custom theme exists but requires redesign for the directive's dense clinical/monitoring workspace. |
| `tools/` | Training, export, validation, smoke checks. | Validation artifacts need reproducible model/data provenance; focused unittest coverage exists for review and dataset export. |

## Target architecture (incremental, keep Streamlit)

Keep Streamlit as the current UI while extracting stable service interfaces. Use explicit provider interfaces so simulation is a selectable provider, never an implicit real sensor or notification. Keep SQLite for local PoC scale, but make schema and repositories portable to a managed SQL database.

```mermaid
flowchart TB
  subgraph UI[Presentation]
    AUTH[Authentication + role policy]
    PAGES[Live / Cases / Vet / Environment / Dashboard / Dataset]
  end
  subgraph DOMAIN[Domain services]
    INGEST[CameraSource interface]
    INFER[Detector interface]
    TRACK[Tracker interface]
    TEMP[Temporal behavior + posture evidence]
    CASE[Incident service + adjudication]
    CLIN[Veterinary service]
    ENV[SensorProvider interface]
    NOTIFY[NotificationProvider interface]
    DATASET[Dataset curation/export service]
  end
  subgraph STORAGE[Persistence and artifacts]
    REPO[(Repositories / versioned SQL schema)]
    OBJ[Evidence/artifact store]
    AUDIT[Append-only action/audit history]
  end
  PAGES --> AUTH
  PAGES --> INGEST --> INFER --> TRACK --> TEMP --> CASE
  CASE --> REPO
  CASE --> OBJ
  CASE --> AUDIT
  CLIN --> REPO
  CLIN --> AUDIT
  CLIN --> NOTIFY
  ENV --> REPO
  DATASET --> REPO
  DATASET --> OBJ
```

## Data model and relationships

### Current schema

- `cases`: one row per suspected incident, with farm/house text, zone, status, review state, reviewer/time/note, reviewed posture and reviewer/time, age, posture/profile JSON, score, movement timeline JSON, evidence paths, and report path.
- `vet_actions`: generic timestamp/action/detail/vet name, foreign key to `cases` (foreign-key enforcement is enabled for SQLite connections).
- `sensor_log`: timestamp and four environmental values plus alert metric names.

`review_state` begins as `pending` and remains separate from the original case workflow `status`. Case decisions store the authenticated UI user's display name and role supplied by Streamlit; the current service checks role strings, but does not bind them to a cryptographic identity or farm assignment.

### Target entities

1. `users` and `role_assignments` (hashed credentials or external identity subject; role checked by service policy).
2. `farms` → `houses` → `cameras` and `flocks` (with flock age history and timezone).
3. `detection_events` → `tracking_observations` (temporary track IDs scoped by camera/session; never present them as permanent identities).
4. `cases` with explicit lifecycle (`suspected`, `under_observation`, `confirmed`, `false_alarm`, `resolved`, `closed`) and separate AI evidence vs human/veterinary decision fields.
5. `case_evidence` with media type, capture window, storage URI, checksum, and retention metadata.
6. `veterinary_reviews`, `examinations`, `diagnoses`, `treatments`, `vaccinations`, `appointments`, and `follow_ups` as typed records linked to cases and users.
7. `environment_readings` with source/provider, sensor ID, timestamp, quality/connection state, and simulated flag.
8. `notifications` with provider, recipient, payload reference, attempts, status, delivery receipt, and error.
9. `dataset_samples` linked to cases/evidence, containing separate model label, reviewer, veterinary confirmation, and export manifest ID.

Use migrations, UTC-aware timestamps, foreign-key enforcement, validation, indexes on farm/house/time/status, and transactional updates for each state transition. Never use a suspected case as a confirmed-mortality label.

## Incident and veterinary lifecycle

```mermaid
stateDiagram-v2
  [*] --> Suspected: temporal evidence threshold
  Suspected --> UnderObservation: operator/vet review
  Suspected --> FalseAlarm: human rejects
  UnderObservation --> Suspected: evidence persists
  UnderObservation --> FalseAlarm: human rejects
  Suspected --> Confirmed: veterinarian confirms
  Confirmed --> VisitBooked: appointment created
  VisitBooked --> Examined: structured examination saved
  Examined --> FollowUp: clinician records plan
  FollowUp --> Resolved: outcome recorded
  Confirmed --> Closed: vet closes with reason
  FalseAlarm --> Closed: audit retained
  Resolved --> Closed: vet closes
```

AI creates a **suspected** event and evidence. A human/veterinarian owns confirmation, diagnosis, and treatment. Diagnosis/treatment records must never be generated as approved clinical actions by the model.

## Camera and inference workflow

1. A `CameraSource` instance opens one selected local file, demo file, upload, webcam, or configured IP source and reports connection/clock/frame metadata.
2. A cached detector emits boxes, class names, and raw detector scores; settings control confidence, NMS, and optional tiled inference.
3. A tracker assigns temporary IDs scoped to the camera stream and exposes lost/reappeared state.
4. Temporal services calculate pixel displacement until calibration exists, inactivity windows, isolation evidence, and posture observations. Each output records method and evidence; heuristics are not described as clinically validated.
5. A mortality rule combines observations over time and creates only a `suspected` case.
6. The evidence service captures pre-event and post-event buffers, writes a checksum, and associates artifacts to the case.
7. The operator/veterinarian confirms, rejects, or observes the incident; all transitions enter an audit history.

## Environment architecture

`SensorProvider` should define `read()`, `health()`, and configuration. `SimulatedSensorProvider` remains for demos and always labels each row and chart **SIMULATED**. Production adapters (MQTT/Modbus/serial/HTTP gateway) are selected explicitly and report disconnected/stale states. Threshold alerts are observations; correlation with behaviour/cases is not presented as causation.

## Notifications and appointments

Retain the JSONL outbox as `LocalOutboxProvider` for offline/demo use. Define provider adapters for email or WhatsApp Business only after credentials are available; load secrets from environment/configuration, redact them from logs, retry safely, and display `queued`, `sent`, `delivered`, or `failed` accurately. Appointment scheduling is a persisted service with timezone-aware start/end, clinician, status, reschedule/cancel history, and follow-up reminders.

## Dataset architecture

Create samples only from curated snapshots with stable case/evidence IDs and checksums. Store model suspicion separately from operator label and veterinary confirmation. Export the requested `images/`, `labels/`, `metadata/`, `labels.csv`, `classes.txt`, and `dataset_manifest.json`; validate image decode, labels, duplicates, class distribution, and provenance before export. Do not infer confirmed mortality from a suspicion score.

## Deployment boundary

The local PoC uses SQLite and local files. Streamlit Cloud has ephemeral storage and cannot access a user's local webcam or private farm RTSP stream. Production needs persistent managed storage, an edge camera/inference gateway, real sensor and notification providers, protected secrets, and an identity provider. ONNX is the lightweight inference path; Torch/Ultralytics is the training/local path. Model parity and reported metrics need reproducible CI evidence before release claims.
