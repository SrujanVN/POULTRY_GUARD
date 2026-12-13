"""SQLite persistence.

Implements PDF requirements #4 (automatic documentation / case registration in a
database) and #7 (veterinary action logging), plus a sensor log for the
environmental early-warning history.
"""
from __future__ import annotations
import sqlite3
import json
import time
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL,
    chick_ref TEXT,          -- e.g. bird track id formatted as 025
    farm_id TEXT,
    house_id TEXT,
    zone TEXT,
    status TEXT,             -- open | vet_notified | visit_booked | examined | closed
    age_days INTEGER,
    detected_time TEXT,      -- HH:MM:SS
    posture TEXT,
    posture_profile TEXT,    -- json
    immobile_s REAL,
    isolation REAL,
    score REAL,
    reason TEXT,
    snapshot_path TEXT,
    clip_path TEXT,          -- short video clip captured around the event
    report_path TEXT,        -- auto-generated case report saved to disk
    premortality TEXT        -- json timeline
);
CREATE TABLE IF NOT EXISTS vet_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER,
    created_at REAL,
    action TEXT,             -- notified | booked | diagnosis | treatment | vaccination | closed
    detail TEXT,
    vet_name TEXT,
    FOREIGN KEY(case_id) REFERENCES cases(id)
);
CREATE TABLE IF NOT EXISTS sensor_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    t REAL, temp_c REAL, humidity REAL, co2_ppm REAL, nh3_ppm REAL, alerts TEXT
);
"""


class DB:
    def __init__(self, path: str | Path | None = None):
        self.path = str(path or config.DB_PATH)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self):
        """Add columns to an existing DB created by an older schema."""
        have = {r[1] for r in self.conn.execute("PRAGMA table_info(cases)")}
        migrations = {
            "clip_path": "TEXT",
            "report_path": "TEXT",
            # Human review is deliberately separate from the existing vet
            # workflow status. A generated case starts pending and remains an
            # AI suspicion until a person records a decision.
            "review_state": "TEXT NOT NULL DEFAULT 'pending'",
            "reviewed_by": "TEXT",
            "reviewed_at": "REAL",
            "review_note": "TEXT NOT NULL DEFAULT ''",
            "reviewed_posture": "TEXT",
            "posture_reviewed_by": "TEXT",
            "posture_reviewed_at": "REAL",
        }
        for col, sql_type in migrations.items():
            if col not in have:
                self.conn.execute(f"ALTER TABLE cases ADD COLUMN {col} {sql_type}")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_cases_review ON cases(review_state)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_cases_farm_house_time "
                          "ON cases(farm_id, house_id, created_at)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_actions_case ON vet_actions(case_id)")
        self.conn.execute("PRAGMA user_version = 2")

    # ---- cases ----
    def add_case(self, **kw) -> int:
        kw.setdefault("created_at", time.time())
        kw.setdefault("status", "open")
        kw.setdefault("review_state", "pending")
        allowed = {r[1] for r in self.conn.execute("PRAGMA table_info(cases)")}
        unknown = set(kw) - allowed
        if unknown:
            raise ValueError(f"Unknown case fields: {', '.join(sorted(unknown))}")
        for jk in ("posture_profile", "premortality"):
            if isinstance(kw.get(jk), (dict, list)):
                kw[jk] = json.dumps(kw[jk])
        cols = ",".join(kw.keys())
        qs = ",".join("?" * len(kw))
        cur = self.conn.execute(f"INSERT INTO cases ({cols}) VALUES ({qs})", list(kw.values()))
        self.conn.commit()
        return cur.lastrowid

    def update_case(self, case_id: int, **kw):
        if not kw:
            return
        allowed = {r[1] for r in self.conn.execute("PRAGMA table_info(cases)")}
        unknown = set(kw) - allowed
        if unknown:
            raise ValueError(f"Unknown case fields: {', '.join(sorted(unknown))}")
        sets = ",".join(f"{k}=?" for k in kw)
        cur = self.conn.execute(f"UPDATE cases SET {sets} WHERE id=?", [*kw.values(), case_id])
        if cur.rowcount == 0:
            raise KeyError(f"Case {case_id} not found")
        self.conn.commit()
        self._refresh_report(case_id)

    def record_case_review(self, case_id: int, decision: str, reviewer: str,
                           role: str, note: str = ""):
        """Record a human mortality decision with service-level role checks."""
        transitions = {"under_observation", "confirmed_mortality", "false_alarm", "resolved"}
        if decision not in transitions:
            raise ValueError(f"Unsupported review decision: {decision}")
        if role not in {"admin", "vet", "operator"}:
            raise PermissionError("This role cannot review mortality cases")
        if decision == "confirmed_mortality" and role not in {"admin", "vet"}:
            raise PermissionError("Only veterinary or administrator roles may confirm mortality")
        if decision == "resolved" and role not in {"admin", "vet"}:
            raise PermissionError("Only veterinary or administrator roles may resolve a confirmed case")
        reviewer = (reviewer or "").strip()
        if not reviewer:
            raise ValueError("A reviewer name is required")
        note = (note or "").strip()
        if not note:
            raise ValueError("A review note is required")
        case = self.get_case(case_id)
        if case is None:
            raise KeyError(f"Case {case_id} not found")
        current = case.get("review_state") or "pending"
        allowed_next = {
            "pending": {"under_observation", "confirmed_mortality", "false_alarm"},
            "under_observation": {"under_observation", "confirmed_mortality", "false_alarm"},
            "confirmed_mortality": {"confirmed_mortality", "resolved"},
            "false_alarm": set(),
            "resolved": set(),
        }
        if decision not in allowed_next.get(current, set()):
            raise ValueError(f"Cannot change review state from {current} to {decision}")
        now = time.time()
        with self.conn:
            self.conn.execute(
                "UPDATE cases SET review_state=?, reviewed_by=?, reviewed_at=?, review_note=? WHERE id=?",
                (decision, reviewer, now, note, case_id))
            self.conn.execute(
                "INSERT INTO vet_actions (case_id, created_at, action, detail, vet_name) VALUES (?,?,?,?,?)",
                (case_id, now, f"case_{decision}", note, reviewer))
        self._refresh_report(case_id)

    def record_posture_review(self, case_id: int, posture: str, reviewer: str, role: str):
        """Store a human-reviewed posture label separately from AI output."""
        if role not in {"admin", "vet"}:
            raise PermissionError("Only veterinary or administrator roles may review posture labels")
        if posture not in config.POSTURE_LABELS:
            raise ValueError(f"Unsupported posture label: {posture}")
        reviewer = (reviewer or "").strip()
        if not reviewer:
            raise ValueError("A reviewer name is required")
        now = time.time()
        with self.conn:
            cur = self.conn.execute(
                "UPDATE cases SET reviewed_posture=?, posture_reviewed_by=?, posture_reviewed_at=? WHERE id=?",
                (posture, reviewer, now, case_id))
            if cur.rowcount == 0:
                raise KeyError(f"Case {case_id} not found")
            self.conn.execute(
                "INSERT INTO vet_actions (case_id, created_at, action, detail, vet_name) VALUES (?,?,?,?,?)",
                (case_id, now, "posture_review", posture, reviewer))
        self._refresh_report(case_id)

    def _refresh_report(self, case_id: int):
        """Refresh an already-created report after case history changes."""
        try:
            case = self.get_case(case_id)
            path = Path(case["report_path"]) if case and case.get("report_path") else None
            if path and path.is_file():
                from .reporting import build_case_report
                path.write_text(build_case_report(case, self.actions_for(case_id)), encoding="utf-8")
        except (OSError, ValueError, TypeError):
            # The database remains authoritative; a report can be regenerated
            # from the stored case and action history if its file is unavailable.
            return

    def curated_dataset_cases(self):
        """Cases with an explicit human posture label, never raw AI labels."""
        rows = self.conn.execute(
            "SELECT * FROM cases WHERE reviewed_posture IS NOT NULL "
            "AND posture_reviewed_by IS NOT NULL ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_case(self, case_id: int):
        r = self.conn.execute("SELECT * FROM cases WHERE id=?", (case_id,)).fetchone()
        return dict(r) if r else None

    def list_cases(self, status: str | None = None):
        if status:
            rows = self.conn.execute("SELECT * FROM cases WHERE status=? ORDER BY id DESC", (status,)).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM cases ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def count_cases(self, status: str | None = None) -> int:
        if status:
            return self.conn.execute("SELECT COUNT(*) FROM cases WHERE status=?", (status,)).fetchone()[0]
        return self.conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]

    # ---- vet actions ----
    def close_case(self, case_id: int, vet_name: str = "", detail: str | None = None):
        """Close a case and log the veterinary action in one transaction."""
        with self.conn:
            cur = self.conn.execute(
                "UPDATE cases SET status='closed' WHERE id=? AND status!='closed'",
                (case_id,))
            if cur.rowcount == 0:
                exists = self.conn.execute(
                    "SELECT 1 FROM cases WHERE id=?", (case_id,)).fetchone()
                if not exists:
                    raise KeyError(f"Case {case_id} not found")
                return False
            self.conn.execute(
                "INSERT INTO vet_actions (case_id, created_at, action, detail, vet_name) "
                "VALUES (?,?,?,?,?)",
                (case_id, time.time(), "closed",
                 detail or "Mortality case closed by veterinarian", vet_name))
        self._refresh_report(case_id)
        return True

    def add_action(self, case_id: int, action: str, detail: str = "", vet_name: str = ""):
        self.conn.execute(
            "INSERT INTO vet_actions (case_id, created_at, action, detail, vet_name) VALUES (?,?,?,?,?)",
            (case_id, time.time(), action, detail, vet_name))
        self.conn.commit()
        self._refresh_report(case_id)

    def actions_for(self, case_id: int):
        rows = self.conn.execute("SELECT * FROM vet_actions WHERE case_id=? ORDER BY id", (case_id,)).fetchall()
        return [dict(r) for r in rows]

    # ---- sensors ----
    def log_sensor(self, r, alerts):
        self.conn.execute(
            "INSERT INTO sensor_log (t, temp_c, humidity, co2_ppm, nh3_ppm, alerts) VALUES (?,?,?,?,?,?)",
            (r.t, r.temp_c, r.humidity, r.co2_ppm, r.nh3_ppm, json.dumps([a.metric for a in alerts])))
        self.conn.commit()

    def recent_sensors(self, limit: int = 300):
        rows = self.conn.execute("SELECT * FROM sensor_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def close(self):
        self.conn.close()
