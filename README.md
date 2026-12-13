# 🐔 PoultryGuard — AI Smart Poultry Health Monitoring (Proof of Concept)

End-to-end prototype of the **AI-Based Smart Poultry Health Monitoring, Mortality
Detection, and Veterinary Response System** described in the project brief.
It runs as a **Streamlit** app, uses a **freely available dataset**, a real
**YOLO** detector, and demonstrates how the system integrates with cameras via
**live video feeds** (demo loop, webcam, or RTSP/HTTP IP cameras).

> This is a proof of concept. Several items in the original requirements are
> simulated or incomplete; see [the repository audit](PROJECT_AUDIT.md) and
> [development roadmap](DEVELOPMENT_ROADMAP.md) for tested status and remaining work.

---

## 1. Quick start

```bash
cd PoultryGuard_PoC
python -m pip install -r requirements.txt
streamlit run app.py                   # or double-click run_app.bat on Windows
```

The runtime uses CPU ONNX inference. The demo video uses the single-class
chicken detector (`models/chicken.onnx`); uploaded images, uploaded videos,
webcam, and IP camera sources use the activity detector
(`models/chicken_activity_e1.onnx`). Both ONNX files must be present. For local
Windows setup, create and activate a virtual environment before installing the
requirements.

Then in the browser:
1. **Sign in** — choose a demo account (see below). Pick language (English/العربية)
   and light/dark with the toggles at the top of the login screen or sidebar.
2. Pick a **Camera source** in the sidebar — start with *Demo video (sample loop)*.
3. Click **▶ Start** — watch live detection, counting, tracking and the zone grid.
4. Click **🧪 Inject demo mortality** to fire the full mortality → case → vet flow.
5. Walk the tabs available to your role.

The app selects its detector by camera source as described above. Check that
both ONNX model files exist in `models/` before starting the application.

### Mortality and veterinary cases
Mortality Cases and Vet Console show active cases first, with current status,
evidence, report, and action history. When a veterinarian closes a case, it is
removed from the active list and remains selectable in closed-case history on
both pages. Closure is logged in the shared SQLite database. Farm-visit booking
is not currently exposed in the UI; vet notifications use a local outbox stub.

### Case review and training export
New detections begin as **pending human review**. A named reviewer must enter a
reason to mark a case under observation, a false alarm, or confirmed mortality.
Only a veterinarian or administrator can confirm mortality, resolve a confirmed
case, or approve a posture label for training. The app retains the model's
posture prediction separately from the human-reviewed label. Dataset Export
includes only decodable images with an approved human posture label; mortality
review remains separate metadata. These service checks use the role supplied by
the current demo login and are not a substitute for production identity or farm
scope enforcement.

Run the focused acceptance suite from the repository root:

```bash
python -m unittest discover -v
```

The cloud smoke script is `python tools/smoke_deployment.py`; it checks cloud
imports, blank-frame ONNX inference, and Streamlit HTTP startup.

### Access, roles, languages & themes
- **Login & roles** (`poultryguard/auth.py`) — each role sees only its tabs:
  | Demo login | Role | Tabs |
  |---|---|---|
  | `admin` / `admin123` | Administrator | all 7 |
  | `vet` / `vet123` | Veterinarian | Live, Cases, Vet Console, Environment, Dashboard, Requirements |
  | `operator` / `farm123` | Farm Operator | Live, Environment, Dashboard |

  These are **demo credentials** for the PoC. In production replace `USERS` with a
  real identity store (hashed passwords / SSO) — the `authenticate()` /
  `allowed_tabs()` interface is unchanged.
- **Bilingual** (`poultryguard/i18n.py`) — full **English / Arabic** UI with
  right-to-left layout and Arabic (Cairo) typography in Arabic mode.
- **Themes** — a **light / dark** toggle (custom switch); the whole app re-themes
  via CSS variables.

---

## 2. How it maps to every requirement in the brief

| # | Requirement (brief) | Where it lives | Tab |
|---|---|---|---|
| 1 | Live chick counting (object detection) | `detector.py`, `pipeline.py` | Live Monitor |
| 2 | Mortality detection (multi-frame immobility + posture) | `behavior.py`, `mortality.py` | Live Monitor |
| 3 | Location identification (zone / coordinates) | `zones.py` | Mortality Cases |
| 4 | Automatic documentation (snapshot + DB registration) | `pipeline._open_case`, `database.py` | Mortality Cases |
| 5 | Body-shape / posture analysis | `posture.py` | Mortality Cases |
| 6 | Vet case file + notification outbox | `reporting.py`, `vet.py` | Mortality Cases |
| 7 | Vet action logging (diagnosis / treatment / vaccination / closure) | `database.vet_actions` | Vet Console |
| + | Posture classification at mortality (body profile) | `posture.PostureResult.profile` | Mortality Cases |
| + | Pre-mortality behaviour look-back (30–60 min) | `behavior.premortality_timeline` | Mortality Cases |
| + | Environmental early-warning (temp / humidity / CO₂ / NH₃) | `sensors.py` | Environment |
| + | Build a "Mortality Posture Dataset" | Dataset Export tab | Dataset Export |

**Application pipeline:**

```
Camera source → source-selected ONNX model → Chick Detection → Individual/Group Tracking → Movement & Behaviour
Analysis → Abnormal Behaviour / Immobility → Posture Classification → Suspected
Mortality → Location Identification → Automatic Documentation → Case Registration
→ Vet Notification Outbox → Exam / Diagnosis / Treatment / Vaccination
→ Follow-up → Case Closure & DB Update → Closed-case History
```

---

## 3. Architecture

```
app.py                      Streamlit UI (7 tabs)
poultryguard/
  config.py                 settings, thresholds, zone grid, environment bands
  detector.py               YOLO wrapper (counting) + pluggable chicken weights
  posture.py                posture / body-condition classifier (geometry; model-pluggable)
  behavior.py               per-track motion history (speed, immobility, isolation)
  mortality.py              immobility + posture → mortality state machine
  zones.py                  frame → zone id ("Zone B") localisation
  sensors.py                environmental sensor sim + early-warning fusion
  database.py               SQLite (cases, vet actions, sensor log)
  reporting.py              automatic veterinary case report
  vet.py                    vet notification outbox (mock gateway)
  draw.py                   overlays (boxes, ids, counter, zone grid, alerts)
  pipeline.py               per-frame orchestrator (ties it all together)
tools/train_chicken.py      fine-tune the detector on the chicken dataset
data/                       sample images + generated demo_flock.mp4
models/                     primary chicken-count model + separate activity-model candidate
cases/                      auto-saved evidence snapshots + vet outbox
```

### Camera / live-feed integration
`app.py` reads frames through OpenCV `VideoCapture`, so the same pipeline drives:
- **Demo video** (`data/demo_flock.mp4`, generated from the sample images),
- **Local webcam** (`VideoCapture(0)`),
- **IP cameras** via **RTSP/HTTP** URL (e.g. `rtsp://user:pass@192.168.1.50:554/stream1`) —
  this is the production path: point it at a barn camera and it streams live.

---

## 4. Active trained detector

The bundled demo video retains the supplied YOLO11s single-class chicken
detector. Uploaded images, uploaded videos, webcam, and IP camera use the newer
`chicken_activity_e1` YOLO model trained on `eat-drink`, `moving`, and `rest`.
The routes select the model by source and share the same pipeline. On the demo
clip the chicken detector returned about 200 boxes per sampled frame, while the
activity model returned 6–14; keeping the demo on the chicken detector preserves
its previous dense-flock results. Non-demo image and video results show each
detected bird's activity class and the Resting, Moving, and Eating/Drinking
counts. Still images also show the model's per-bird labels. These are model
predictions; a still-image `moving` label cannot establish actual motion without
temporal frames.

- Active PyTorch checkpoint: `models/chicken.pt`
- Active CPU/cloud artifact: `models/chicken.onnx`
- Active model metadata and hashes: `models/chicken_active_model.json`
- Activity checkpoint/export for non-demo sources:
  `models/chicken_activity_e1.pt` and `models/chicken_activity_e1.onnx`
- Training archive for the active counter: `poultryguard_results.zip`

The archive reports test precision 0.7110, recall 0.8647, mAP@50 0.8233 and
mAP@50–95 0.6679. These are recorded training-run metrics, not a fresh
independent evaluation. Dataset/test provenance still needs verification.
The E0 baseline remains available as `models/chicken_e0.pt` and
`models/chicken_e0.onnx`.

---

## 5. Notes on the PoC scope (honest boundaries)

- **Posture** uses a transparent geometry proxy (box shape + motion) behind a
  `PostureClassifier.predict()` interface. Drop a CNN trained on the *Mortality
  Posture Dataset* into `models/posture.*` to replace it — nothing else changes.
- **Mortality** is real multi-frame immobility + posture logic. The *Inject demo
  mortality* button forces one bird to "suspected" so the case→vet workflow is
  demonstrable on any feed; the underlying detector still fires on genuinely
  motionless birds.
- **Environmental sensors** are simulated (realistic drift + injectable
  anomalies) behind an interface a real Modbus/MQTT feed replaces.
- **Vet notifications** write to a local outbox (`cases/vet_outbox.jsonl`);
  connect `vet._send` to an email/SMS/WhatsApp gateway for actual delivery.
  Farm-visit booking is not currently exposed in the UI.

## 6. Deploy to Streamlit Community Cloud

The app is packaged to run on Streamlit Cloud using **ONNX Runtime**. The
PyTorch + Ultralytics stack is only needed for local PyTorch inference or export.
Both `models/chicken.onnx` and `models/chicken_activity_e1.onnx` are required:
the demo selects the former, and other camera/upload sources select the latter.

**Files that make it deployable**
| File | Purpose |
|---|---|
| `requirements.txt` | Lightweight runtime: `streamlit`, `onnxruntime`, `supervision`, `opencv-python-headless`, `numpy`, `pandas`. No torch/ultralytics. |
| `requirements-dev.txt` | Development stack for PyTorch inference and ONNX export. |
| `requirements-e1.txt` | Pinned Python 3.12 dependencies for E1 YOLO training. |
| `packages.txt` | apt libs (`libgl1`, `libglib2.0-0`) for OpenCV. |
| `.gitignore` | Keeps the repo small — excludes `datasets/`, `models/train/`, `runs/`, `*.db`, `cases/`. |
| `models/chicken.onnx` | The primary chicken counter the app loads (commit this). |
| `models/chicken_activity_e1.onnx` | YOLO activity model used by non-demo sources (commit this). |
| `.github/workflows/export-onnx.yml` | CI that exports the activity model from its paired checkpoint. |

**Steps**
1. Push the repo to GitHub **including** `models/chicken.onnx`,
   `models/chicken_activity_e1.onnx`, their paired checkpoints and metadata,
   `data/demo_flock.mp4`, and `data/samples/`. The `.gitignore` excludes runtime
   records and source training datasets.
2. On <https://share.streamlit.io> → *New app* → pick the repo, branch, and `app.py`.
   **Select Python 3.12** in *Advanced settings* for consistency with local development.
   `.python-version` records that local preference, but does not change an existing
   Community Cloud deployment's interpreter. The runtime requirements also support
   Python 3.14 using a compatible NumPy version.
3. Deploy. First build installs the light stack (~1–2 min) and the app comes up on
   the demo video.

### Troubleshooting missing OpenCV

`import cv2` comes from `opencv-python-headless`, already listed in the root
`requirements.txt`. A missing module means the active environment lacks that
package. Read the Python version and the full Python installation log before
attributing the failure to system libraries.

The previous `numpy<2.3` constraint had no Python 3.14 binary wheels. The
requirements now preserve that constraint below Python 3.14 and allow
`numpy>=2.3,<3` on Python 3.14 and later. Current OpenCV and ONNX Runtime releases
have compatible wheels, so changing this requirements file triggers a dependency
rebuild without requiring deletion of the deployed app.

If you prefer Python 3.12, Community Cloud requires deleting and redeploying an
existing app to change its interpreter. First preserve the app's repository,
branch, entrypoint, custom subdomain and secrets privately. On the new deployment,
choose Python 3.12 in Advanced settings. A reboot or a commit to
`.python-version` alone does not change an existing deployment's Python version.
See [Streamlit's Python-version instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python).

The deployment smoke workflow installs binary wheels on Linux for Python 3.12 and
3.14, checks OpenCV and ByteTrack, runs CPU ONNX inference, and renders the
Streamlit login page. It deliberately excludes the large training dataset.

**Backend selection** — `poultryguard/detector.py::build_detector()` reads
`POULTRYGUARD_BACKEND` (`auto` | `onnx` | `torch`) for the default chicken
detector. The live monitor then selects `chicken.onnx` for the demo source and
`chicken_activity_e1.onnx` for all other sources. Both use local ONNX Runtime;
the Roboflow activity model does not require a cloud API call. Set `torch`
explicitly to use the paired default chicken checkpoint.

**Exporting the activity model** — `.github/workflows/export-onnx.yml` runs
when `models/chicken_activity_e1.pt` changes. It exports
`models/chicken_activity_e1.onnx`, refreshes its metadata checksums and commits
both artifacts so the cloud runtime workflow can validate the deployed model.

**Cloud limitations to know**
- **Cameras:** the cloud server can't reach a local webcam or a farm RTSP stream —
  use *Demo video* or *Upload* there. Webcam/RTSP are for local / edge deployments.
- **Storage is ephemeral:** the SQLite DB and saved snapshots reset when the app
  reboots. Fine for a demo; a real deployment points `config.DB_PATH` at a managed DB.

## 7. From PoC to product
Edge inference box per house (Jetson), real RTSP cameras + sensor nodes, a
posture CNN trained on captured data, fleet/multi-house backend, mobile vet app,
and auth/roles. See the accompanying cost model for the commercial build-out.

---

*AI output is decision-support / early-warning. The attending veterinarian makes
the final diagnosis and treatment decision.*
