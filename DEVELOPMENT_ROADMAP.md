# PoultryGuard Development Roadmap

This roadmap keeps Streamlit and the existing working detector/pipeline while closing correctness, clinical-safety, persistence, and integration gaps in sequence. Each phase has exit criteria; the current UI and demo credentials remain development-only until the authentication phase is complete.

## Phase 0 — Audit and baseline (documents complete; runtime baseline pending)

- [x] Inspect repository structure, app modules, detector artifacts, workflow, data files, requirements, and current UI.
- [x] Create a requirement-by-requirement audit.
- [x] Document current and target architecture.
- [x] Define phased implementation and concrete acceptance criteria.
- [x] Run the deployment smoke script in the Python 3.12 environment. The prior `AppTest` login render hung after inference, so the script now checks a real headless Streamlit server over HTTP. The revised script passed after allowing localhost socket binding.
- [ ] Reproduce model metrics from committed weights/data with hashes and consistent split counts.

**Exit:** project audit and smoke baseline are recorded. Model metrics are still unreproduced.

## Phase 1 — Case safety, human adjudication, and curated dataset

1. [x] Add a distinct human review state and preserve AI suspicion and human decision separately. The review lifecycle covers pending, observation, confirmation, false alarm, and resolution; existing workflow status remains separate.
2. [x] Add operator review/rejection and vet/admin confirmation/resolution with actor, timestamp, note, and action history. Treatment approval remains veterinarian-owned.
3. [x] Restrict training export to images with human-reviewed posture labels. Export retains the AI posture separately and carries case ID, mortality review provenance, checksum, and manifest. Missing farm/house/age/zone fields remain explicit gaps, not inferred labels.
4. [x] Add tests for mortality thresholds and duplicate case prevention, review permissions/transitions, foreign keys/input validation, curated dataset filtering, label provenance, and duplicate images.
5. [x] Add a visible bilingual “heuristic / decision support” note to Live Monitor and Mortality Cases so geometry posture and mortality scoring are not presented as diagnosis.

**Exit:** core review, mortality thresholds, and export paths are implemented and test-covered. Remaining Phase 1 work: review labels on every report/export surface and media/export failure handling.

## Phase 2 — Persistence, integrity, and authorization (partially implemented)

1. [x] Introduce schema versioning, foreign-key enforcement, indexes, input validation, and transactions for case/action updates. Review timestamps are UTC Unix epochs. Report file refresh is best-effort and still not transactional with SQLite.
2. [ ] Add repository/service boundaries while keeping SQLite for local PoC scale. DB close support exists; add app lifecycle cleanup and concurrency tests.
3. Enforce role and case/farm scope in service methods, not only navigation. Keep demo users explicitly local-only; add a secure configured identity provider/password hasher before production use.
4. Add typed records for examinations, diagnoses, treatments, vaccinations, appointments, and follow-ups; keep append-only veterinary history.
5. Add persistence/restart, migration, permission-boundary, and transaction-failure tests.

**Exit:** durable records survive restarts, role violations are rejected by service operations, and migrations are tested.

## Phase 3 — Camera reliability and incident evidence

1. Create a camera-source interface with explicit camera IDs, source health, frame timestamps, and deterministic cleanup.
2. [x] Fix upload identity using content hashes, use content bytes without pointer-dependent reads, and release capture on stop/logout/source failure. Missing-source/disconnect/resolution-change acceptance checks remain.
3. Improve evidence capture with configurable pre/post-event windows, correct crop coordinates, media checksums, write errors, and retention metadata.
4. Add tracking and video-replay acceptance cases for occlusion, track loss, ID stability, and no duplicate incident creation.

**Exit:** each source has tested lifecycle and a case references valid, traceable evidence.

## Phase 4 — Model and behaviour validation

1. Reproduce detector metrics against one documented held-out split; record weight hashes, dataset revision/license, dependency versions, image counts, and exact command.
2. Test Torch/ONNX parity using actual held-out images rather than only blank frames.
3. Separate resting, reduced movement, isolation, abnormal gait, and distress evidence; keep outputs heuristic until labelled farm footage supports trained models.
4. Extend configurable history windows to the specified 30–60-minute look-back with bounded storage and profiling.
5. Keep the current geometry posture proxy; design/validate a posture dataset before training any posture model.

**Exit:** model metrics are reproducible and behaviour claims match evidence and temporal test results.

## Phase 5 — Real integrations and operations

1. Add explicit simulated and production sensor providers; support MQTT/Modbus/serial/HTTP adapters only with a documented device contract.
2. Add sensor freshness, disconnection alerts, source labels, calibration/configuration, and persisted environmental history.
3. Add a notification provider interface with local outbox, retry/error/delivery status, and secret-backed production adapters.
4. Persist appointments and reminders with timezone, assignment, status, reschedule/cancel history, and delivery audit.
5. Exercise integration providers in sandbox/test mode; never report delivery as successful until acknowledged by the provider.

**Exit:** UI clearly labels simulated versus real values, and external delivery/appointment state is accurate and durable.

## Phase 6 — Dashboard, accessibility, and product UX

1. Drive metrics exclusively from persisted records; represent unavailable data explicitly.
2. Add farm/house/date/age/zone/status filters and suspected-versus-confirmed statistics.
3. Redesign Live Monitor around the camera feed; redesign case and veterinary screens around evidence and clinical records.
4. Consolidate typography, spacing, status colors, tables, responsive navigation, Arabic RTL, and keyboard/screen-reader behavior.
5. Add visual regression and accessibility checks after core workflows stabilize.

**Exit:** the app meets the professional agricultural/veterinary UI direction without weakening the data model or workflow.

## Phase 7 — Deployment readiness

- Pin/lock tested runtime and training dependencies separately.
- Add CI for unit tests, migration tests, cloud smoke checks, and ONNX export validation.
- Make model artifact and dataset provenance checks part of release review.
- Document local/edge/cloud boundaries, database backup/restore, environment variables, secrets, retention, and incident response.
- Profile sustained video sessions, memory, inference latency, and concurrent access on target hardware.

**Exit:** release is reproducible, observable, backed up, and explicitly scoped to validated hardware and integrations.

## Priority for the next implementation increment

Phase 1 safety-critical paths are now in place. Continue Phase 1 with remaining UI and media edge cases, then complete Phase 2 identity-bound authorization and vet records before adding external sensor integrations or presenting model performance as field validated.
