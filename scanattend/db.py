"""SQLite database: faculty, classes, students, sessions, attendance."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from flask import current_app, g

SCHEMA = """
CREATE TABLE IF NOT EXISTS faculty (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    department TEXT DEFAULT '',
    pw_hash TEXT NOT NULL,
    portal_user TEXT DEFAULT '',
    created_at TEXT DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS classes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    faculty_id INTEGER NOT NULL REFERENCES faculty(id),
    name TEXT NOT NULL,              -- e.g. "CSBS III Sem - A"
    course_code TEXT DEFAULT '',
    course_name TEXT DEFAULT '',
    portal_course_id TEXT DEFAULT '',-- id of this course/section on Contineo
    mark_scheme TEXT DEFAULT 'pab',  -- pab | pa | count
    layout TEXT DEFAULT 'sheet',     -- sheet (one mark column) | register (many dates)
    created_at TEXT DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    sl_no INTEGER NOT NULL,
    name TEXT NOT NULL,
    usn TEXT NOT NULL,
    UNIQUE(class_id, usn)
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    date TEXT NOT NULL,
    period TEXT DEFAULT '1',
    status TEXT DEFAULT 'draft',     -- draft | verified | uploaded
    image_path TEXT DEFAULT '',
    scan_json TEXT DEFAULT '',       -- raw recognition output
    portal_ref TEXT DEFAULT '',
    portal_message TEXT DEFAULT '',
    created_at TEXT DEFAULT (datetime('now','localtime')),
    verified_at TEXT,
    uploaded_at TEXT,
    UNIQUE(class_id, date, period)
);
CREATE TABLE IF NOT EXISTS attendance (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    status TEXT NOT NULL CHECK(status IN ('P','AB')),
    source TEXT DEFAULT 'auto',      -- auto | verified | manual
    confidence REAL DEFAULT 0,
    PRIMARY KEY(session_id, student_id)
);
CREATE TABLE IF NOT EXISTS mark_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    faculty_id INTEGER,
    label TEXT NOT NULL CHECK(label IN ('P','AB')),
    feature TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now','localtime'))
);
"""


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        path = Path(current_app.config["DATABASE"])
        path.parent.mkdir(parents=True, exist_ok=True)
        g.db = sqlite3.connect(path)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(_e=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(app):
    with app.app_context():
        db = get_db()
        db.executescript(SCHEMA)
        # upgrade databases created before mark styles existed
        cols = {r["name"] for r in db.execute("PRAGMA table_info(classes)")}
        if "mark_scheme" not in cols:
            db.execute("ALTER TABLE classes ADD COLUMN mark_scheme TEXT DEFAULT 'pab'")
        if "layout" not in cols:
            db.execute("ALTER TABLE classes ADD COLUMN layout TEXT DEFAULT 'sheet'")
        db.commit()
    app.teardown_appcontext(close_db)


def q(sql: str, args=(), one: bool = False):
    cur = get_db().execute(sql, args)
    rows = cur.fetchall()
    return (rows[0] if rows else None) if one else rows


def x(sql: str, args=()) -> int:
    cur = get_db().execute(sql, args)
    get_db().commit()
    return cur.lastrowid


def load_samples() -> tuple[list, list]:
    rows = q("SELECT label, feature FROM mark_samples ORDER BY id DESC LIMIT 3000")
    import numpy as np
    feats = [np.array(json.loads(r["feature"]), dtype=np.float32) for r in rows]
    return feats, [r["label"] for r in rows]
