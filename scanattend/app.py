"""ScanAttend web application (Flask)."""
from __future__ import annotations

import datetime as dt
import functools
import io
import json
import os
import secrets
import threading
import uuid
from pathlib import Path

import pytesseract
from flask import (Flask, abort, flash, g, jsonify, redirect, render_template, request,
                   send_file, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from . import db as dbm
from .db import q, x
from .pipeline import Student, process_sheet
from .register import RegisterNotFound
from .register_pipeline import process_register

SCHEMES = {"pab": "P / AB", "pa": "P / A", "count": "Running count (1, 2, 3 …)"}
LAYOUTS = {"sheet": "Single sheet (one mark column)", "register": "Register (many date columns)"}


def _scheme(v, default="pab"):
    return v if v in SCHEMES else default


def _layout(v, scheme, default="sheet"):
    if scheme == "count":
        return "register"
    return v if v in LAYOUTS else default
from .portal import (PortalConfig, UploadError, build_payload, build_rows, report_xlsx,
                     to_csv, to_xlsx, upload)
from .recognize import MarkClassifier
from .sheets import attendance_pdf, parse_roster, parse_roster_text
from .vision import GridNotFound, load_image

ROOT = Path(__file__).resolve().parents[1]
MIN_ATTENDANCE = float(os.environ.get("MIN_ATTENDANCE", "85"))

classifier = MarkClassifier(threshold=float(os.environ.get("MARK_CONFIDENCE", "0.80")))
_clf_lock = threading.Lock()


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, template_folder=str(ROOT / "templates"),
                static_folder=str(ROOT / "static"), instance_path=str(ROOT / "instance"))
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    key_file = Path(app.instance_path) / "secret_key"
    if not key_file.exists():
        key_file.write_text(secrets.token_hex(32))
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY", key_file.read_text().strip()),
        DATABASE=os.environ.get("SCANATTEND_DB", str(Path(app.instance_path) / "scanattend.db")),
        UPLOAD_DIR=str(Path(app.instance_path) / "uploads"),
        MAX_CONTENT_LENGTH=25 * 1024 * 1024,
        PORTAL=PortalConfig(),
    )
    if test_config:
        app.config.update(test_config)
    Path(app.config["UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)
    dbm.init_db(app)
    with app.app_context():
        _refit_classifier()
    register_routes(app)
    return app


def _refit_classifier():
    feats, labels = dbm.load_samples()
    with _clf_lock:
        classifier.fit(feats, labels)


# --------------------------------------------------------------------------- #
# auth helpers
# --------------------------------------------------------------------------- #
def login_required(view):
    @functools.wraps(view)
    def wrapped(*a, **kw):
        if g.user is None:
            if request.path.startswith("/api/"):
                return jsonify(error="Please log in again."), 401
            return redirect(url_for("login", next=request.path))
        return view(*a, **kw)
    return wrapped


def own_class(class_id: int):
    k = q("SELECT * FROM classes WHERE id=? AND faculty_id=?", (class_id, g.user["id"]), one=True)
    if k is None:
        abort(404)
    return k


def own_session(session_id: int):
    s = q("""SELECT s.* FROM sessions s JOIN classes c ON c.id=s.class_id
             WHERE s.id=? AND c.faculty_id=?""", (session_id, g.user["id"]), one=True)
    if s is None:
        abort(404)
    return s


def roster_of(class_id: int) -> list:
    return q("SELECT * FROM students WHERE class_id=? ORDER BY sl_no, usn", (class_id,))


def session_records(session_id: int) -> list:
    return q("""SELECT st.id AS student_id, st.sl_no, st.name, st.usn, a.status, a.source,
                       a.confidence
                FROM attendance a JOIN students st ON st.id=a.student_id
                WHERE a.session_id=? ORDER BY st.sl_no, st.usn""", (session_id,))


# --------------------------------------------------------------------------- #
# routes
# --------------------------------------------------------------------------- #
def register_routes(app: Flask):

    @app.before_request
    def load_user():
        uid = session.get("uid")
        g.user = q("SELECT * FROM faculty WHERE id=?", (uid,), one=True) if uid else None

    @app.context_processor
    def inject():
        return {"user": g.get("user"), "portal": app.config["PORTAL"], "SCHEMES": SCHEMES, "LAYOUTS": LAYOUTS,
                "today": dt.date.today().isoformat(), "min_pct": MIN_ATTENDANCE}

    # ---------------- auth
    @app.route("/")
    def index():
        return redirect(url_for("dashboard" if g.user else "login"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            f = request.form
            name, email, pw = f.get("name", "").strip(), f.get("email", "").strip().lower(), f.get("password", "")
            if not name or not email or len(pw) < 6:
                flash("Name, email and a password of at least 6 characters are required.", "error")
            elif q("SELECT 1 FROM faculty WHERE email=?", (email,), one=True):
                flash("An account with this email already exists.", "error")
            else:
                uid = x("INSERT INTO faculty(name,email,department,pw_hash,portal_user) VALUES(?,?,?,?,?)",
                        (name, email, f.get("department", "").strip(), generate_password_hash(pw),
                         f.get("portal_user", "").strip()))
                session.clear()
                session["uid"] = uid
                flash("Welcome to ScanAttend! Start by creating a class.", "ok")
                return redirect(url_for("dashboard"))
        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            u = q("SELECT * FROM faculty WHERE email=?", (email,), one=True)
            if u and check_password_hash(u["pw_hash"], request.form.get("password", "")):
                session.clear()
                session["uid"] = u["id"]
                nxt = request.args.get("next", "")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//")
                                else url_for("dashboard"))
            flash("Incorrect email or password.", "error")
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    # ---------------- dashboard & classes
    @app.route("/dashboard")
    @login_required
    def dashboard():
        classes = q("""SELECT c.*, (SELECT COUNT(*) FROM students s WHERE s.class_id=c.id) AS n_students,
                              (SELECT COUNT(*) FROM sessions s WHERE s.class_id=c.id) AS n_sessions
                       FROM classes c WHERE c.faculty_id=? ORDER BY c.name""", (g.user["id"],))
        recent = q("""SELECT s.*, c.name AS class_name, c.course_code,
                        (SELECT COUNT(*) FROM attendance a WHERE a.session_id=s.id AND a.status='P') AS n_p,
                        (SELECT COUNT(*) FROM attendance a WHERE a.session_id=s.id) AS n_all
                      FROM sessions s JOIN classes c ON c.id=s.class_id
                      WHERE c.faculty_id=? ORDER BY s.created_at DESC LIMIT 12""", (g.user["id"],))
        pending = sum(1 for s in recent if s["status"] != "uploaded")
        return render_template("dashboard.html", classes=classes, recent=recent, pending=pending,
                               samples=classifier.n_samples)

    @app.route("/classes/new", methods=["POST"])
    @login_required
    def class_new():
        f = request.form
        if not f.get("name", "").strip():
            flash("Give the class a name, e.g. 'CSBS III Sem - A'.", "error")
            return redirect(url_for("dashboard"))
        sch = _scheme(f.get("mark_scheme"))
        cid = x("INSERT INTO classes(faculty_id,name,course_code,course_name,portal_course_id,mark_scheme,layout)"
                " VALUES(?,?,?,?,?,?,?)",
                (g.user["id"], f["name"].strip(), f.get("course_code", "").strip().upper(),
                 f.get("course_name", "").strip(), f.get("portal_course_id", "").strip(),
                 sch, _layout(f.get("layout"), sch)))
        flash("Class created. Now add the student list.", "ok")
        return redirect(url_for("class_view", class_id=cid))

    @app.route("/classes/<int:class_id>")
    @login_required
    def class_view(class_id):
        k = own_class(class_id)
        students = roster_of(class_id)
        sessions = q("""SELECT s.*,
                          (SELECT COUNT(*) FROM attendance a WHERE a.session_id=s.id AND a.status='P') AS n_p,
                          (SELECT COUNT(*) FROM attendance a WHERE a.session_id=s.id) AS n_all
                        FROM sessions s WHERE class_id=? ORDER BY date DESC, period DESC""", (class_id,))
        stats = {r["student_id"]: r for r in q(
            """SELECT a.student_id, SUM(a.status='P') AS att, COUNT(*) AS held
               FROM attendance a JOIN sessions s ON s.id=a.session_id
               WHERE s.class_id=? AND s.status!='draft' GROUP BY a.student_id""", (class_id,))}
        return render_template("class.html", k=k, students=students, sessions=sessions, stats=stats)

    @app.route("/classes/<int:class_id>/edit", methods=["POST"])
    @login_required
    def class_edit(class_id):
        own_class(class_id)
        f = request.form
        sch = _scheme(f.get("mark_scheme"))
        x("UPDATE classes SET name=?, course_code=?, course_name=?, portal_course_id=?, mark_scheme=?, layout=?"
          " WHERE id=?",
          (f["name"].strip(), f.get("course_code", "").strip().upper(), f.get("course_name", "").strip(),
           f.get("portal_course_id", "").strip(), sch, _layout(f.get("layout"), sch), class_id))
        flash("Class details saved.", "ok")
        return redirect(url_for("class_view", class_id=class_id))

    @app.route("/classes/<int:class_id>/delete", methods=["POST"])
    @login_required
    def class_delete(class_id):
        own_class(class_id)
        x("DELETE FROM classes WHERE id=?", (class_id,))
        flash("Class deleted.", "ok")
        return redirect(url_for("dashboard"))

    @app.route("/classes/<int:class_id>/roster", methods=["POST"])
    @login_required
    def roster_upload(class_id):
        own_class(class_id)
        try:
            if request.files.get("file") and request.files["file"].filename:
                fobj = request.files["file"]
                students = parse_roster(fobj.filename, fobj.read())
            else:
                students = parse_roster_text(request.form.get("text", ""))
                if not students:
                    raise ValueError("No valid USNs found. Use one student per line: USN, Name")
        except ValueError as e:
            flash(str(e), "error")
            return redirect(url_for("class_view", class_id=class_id))
        replace = request.form.get("replace") == "1"
        if replace:
            x("DELETE FROM students WHERE class_id=?", (class_id,))
        added = 0
        for s in students:
            cur = dbm.get_db().execute(
                "INSERT OR IGNORE INTO students(class_id,sl_no,name,usn) VALUES(?,?,?,?)",
                (class_id, s["sl_no"], s["name"], s["usn"]))
            added += cur.rowcount
        dbm.get_db().commit()
        flash(f"{added} student(s) added to the class list.", "ok")
        return redirect(url_for("class_view", class_id=class_id))

    @app.route("/classes/<int:class_id>/students/add", methods=["POST"])
    @login_required
    def student_add(class_id):
        own_class(class_id)
        f = request.form
        usn = f.get("usn", "").strip().upper().replace(" ", "")
        if not usn:
            flash("USN is required.", "error")
        else:
            nxt = (q("SELECT MAX(sl_no) m FROM students WHERE class_id=?", (class_id,), one=True)["m"] or 0) + 1
            try:
                x("INSERT INTO students(class_id,sl_no,name,usn) VALUES(?,?,?,?)",
                  (class_id, int(f.get("sl_no") or nxt), f.get("name", "").strip(), usn))
            except Exception:
                flash("That USN is already in this class.", "error")
        return redirect(url_for("class_view", class_id=class_id))

    @app.route("/students/<int:student_id>/delete", methods=["POST"])
    @login_required
    def student_delete(student_id):
        st = q("""SELECT s.* FROM students s JOIN classes c ON c.id=s.class_id
                  WHERE s.id=? AND c.faculty_id=?""", (student_id, g.user["id"]), one=True)
        if not st:
            abort(404)
        x("DELETE FROM students WHERE id=?", (student_id,))
        return redirect(url_for("class_view", class_id=st["class_id"]))

    @app.route("/classes/<int:class_id>/sheet.pdf")
    @login_required
    def sheet_pdf(class_id):
        k = own_class(class_id)
        pdf = attendance_pdf(k, roster_of(class_id), request.args.get("date", ""),
                             request.args.get("period", ""))
        return send_file(io.BytesIO(pdf), mimetype="application/pdf", as_attachment=False,
                         download_name=f"Attendance sheet {k['name']}.pdf")

    @app.route("/classes/<int:class_id>/register.xlsx")
    @login_required
    def register_xlsx(class_id):
        k = own_class(class_id)
        sessions = q("SELECT * FROM sessions WHERE class_id=? AND status!='draft' ORDER BY date, period",
                     (class_id,))
        matrix = {(r["student_id"], r["session_id"]): r["status"] for r in q(
            """SELECT a.* FROM attendance a JOIN sessions s ON s.id=a.session_id
               WHERE s.class_id=? AND s.status!='draft'""", (class_id,))}
        data = report_xlsx(k, roster_of(class_id), sessions, matrix, MIN_ATTENDANCE)
        return send_file(io.BytesIO(data), as_attachment=True,
                         mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                         download_name=f"Attendance register {k['name']}.xlsx")

    # ---------------- scanning
    @app.route("/scan")
    @login_required
    def scan():
        classes = q("""SELECT c.*, (SELECT COUNT(*) FROM students s WHERE s.class_id=c.id) AS n
                       FROM classes c WHERE faculty_id=? ORDER BY name""", (g.user["id"],))
        return render_template("scan.html", classes=classes,
                               selected=request.args.get("class_id", type=int))

    @app.route("/api/scan", methods=["POST"])
    @login_required
    def api_scan():
        class_id = request.form.get("class_id", type=int)
        k = own_class(class_id)
        date = request.form.get("date") or dt.date.today().isoformat()
        period = (request.form.get("period") or "1").strip()
        mark_col = request.form.get("mark_col", type=int)
        scheme = _scheme(request.form.get("mark_scheme"), k["mark_scheme"] or "pab")
        layout = _layout(request.form.get("layout"), scheme, k["layout"] or "sheet")
        date_col = request.form.get("date_col", type=int)
        roster = [Student(id=s["id"], sl_no=s["sl_no"], name=s["name"], usn=s["usn"])
                  for s in roster_of(class_id)]
        if not roster:
            return jsonify(error="This class has no students yet. Add the student list first."), 400
        existing = q("SELECT * FROM sessions WHERE class_id=? AND date=? AND period=?",
                     (class_id, date, period), one=True)
        if existing and existing["status"] == "uploaded" and request.form.get("force") != "1":
            return jsonify(error="Attendance for this class, date and hour has already been uploaded "
                                 "to Contineo.", conflict=True,
                           session_url=url_for("session_view", session_id=existing["id"])), 409
        files = request.files.getlist("image")
        if not files or not files[0].filename:
            return jsonify(error="No image received."), 400
        all_rows, warnings, preview, seen_ids, columns = [], [], [], set(), {}
        for idx, fobj in enumerate(files):
            raw = fobj.read()
            try:
                img = load_image(raw)
                if layout == "register":
                    res = process_register(img, roster, scheme, date_col)
                else:
                    res = process_sheet(img, roster, classifier, mark_col, scheme)
            except (GridNotFound, RegisterNotFound, ValueError) as e:
                return jsonify(error=(f"Page {idx + 1}: " if len(files) > 1 else "") + str(e)), 422
            except pytesseract.TesseractNotFoundError:
                return jsonify(error="Tesseract OCR is not installed or not found. Install it from "
                                     "https://github.com/UB-Mannheim/tesseract/wiki (default folder), "
                                     "close this terminal, open a new one and start the app again."), 500
            except Exception as e:  # never show a bare 'Server error'
                app.logger.exception("scan failed")
                return jsonify(error=f"Couldn't read this photo ({type(e).__name__}: {e}). "
                                     "The full error is in the terminal."), 500
            name = f"{uuid.uuid4().hex}.jpg"
            (Path(app.config["UPLOAD_DIR"]) / name).write_bytes(raw)
            for r in res.rows:
                d = r.to_dict()
                d["page"] = idx + 1
                if d["student_id"] in seen_ids:
                    d["reasons"].append("Student also appears on another page")
                    d["student_id"] = None
                    d["flagged"] = True
                if d["student_id"]:
                    seen_ids.add(d["student_id"])
                all_rows.append(d)
            warnings += [w for w in res.warnings if "not found on the sheet" not in w]
            preview.append(res.preview)
            columns = res.columns
        warnings = list(dict.fromkeys(warnings))   # same notice from several pages
        missing = [s.__dict__ for s in roster if s.id not in seen_ids]
        if missing:
            warnings.append(f"{len(missing)} student(s) from the class list were not found on the "
                            f"sheet – mark them below.")
        scan = {"rows": all_rows, "warnings": warnings, "missing": missing, "previews": preview,
                "columns": columns, "scheme": scheme, "layout": layout}
        # remember the faculty's choice as this class's default
        if scheme != k["mark_scheme"] or layout != k["layout"]:
            x("UPDATE classes SET mark_scheme=?, layout=? WHERE id=?", (scheme, layout, class_id))
        if existing:
            sid = existing["id"]
            x("""UPDATE sessions SET status='draft', scan_json=?, image_path=?, verified_at=NULL
                 WHERE id=?""", (json.dumps(scan), name, sid))
        else:
            sid = x("INSERT INTO sessions(class_id,date,period,status,image_path,scan_json) VALUES(?,?,?,?,?,?)",
                    (class_id, date, period, "draft", name, json.dumps(scan)))
        n_flag = sum(1 for r in all_rows if r["flagged"]) + len(missing)
        return jsonify(ok=True, session_id=sid, flagged=n_flag, rows=len(all_rows),
                       review_url=url_for("session_review", session_id=sid))

    @app.route("/classes/<int:class_id>/manual", methods=["POST"])
    @login_required
    def manual_session(class_id):
        own_class(class_id)
        date = request.form.get("date") or dt.date.today().isoformat()
        period = request.form.get("period") or "1"
        roster = roster_of(class_id)
        rows = [{"row_index": i, "student_id": s["id"], "usn": s["usn"], "name": s["name"],
                 "sl_no": s["sl_no"], "mark": "P", "confidence": 1.0, "reasons": [], "flagged": False,
                 "mark_img": "", "row_img": "", "usn_read": s["usn"], "match_method": "manual",
                 "feature": None, "page": 1} for i, s in enumerate(roster)]
        scan = {"rows": rows, "warnings": ["Manual entry – everyone starts as Present."],
                "missing": [], "previews": [], "manual": True}
        existing = q("SELECT id FROM sessions WHERE class_id=? AND date=? AND period=?",
                     (class_id, date, period), one=True)
        if existing:
            x("UPDATE sessions SET scan_json=?, status='draft' WHERE id=?", (json.dumps(scan), existing["id"]))
            sid = existing["id"]
        else:
            sid = x("INSERT INTO sessions(class_id,date,period,status,scan_json) VALUES(?,?,?,?,?)",
                    (class_id, date, period, "draft", json.dumps(scan)))
        return redirect(url_for("session_review", session_id=sid))

    # ---------------- verification
    @app.route("/sessions/<int:session_id>/review")
    @login_required
    def session_review(session_id):
        s = own_session(session_id)
        k = own_class(s["class_id"])
        scan = json.loads(s["scan_json"] or "{}")
        current = {r["student_id"]: r["status"] for r in session_records(session_id)}
        for r in scan.get("rows", []):
            if r.get("student_id") in current:
                r["mark"] = current[r["student_id"]]
        return render_template("review.html", s=s, k=k, scan=scan,
                               roster=[dict(r) for r in roster_of(k["id"])],
                               already=bool(current))

    @app.route("/api/sessions/<int:session_id>/save", methods=["POST"])
    @login_required
    def session_save(session_id):
        s = own_session(session_id)
        data = request.get_json(force=True) or {}
        entries = data.get("entries", [])
        valid = {st["id"] for st in roster_of(s["class_id"])}
        seen, clean = set(), []
        for e in entries:
            sid, status = e.get("student_id"), e.get("status")
            if sid not in valid or status not in ("P", "AB"):
                continue
            if sid in seen:
                return jsonify(error="The same student was marked twice. Fix the duplicate rows."), 400
            seen.add(sid)
            clean.append((sid, status, e.get("source", "auto"), float(e.get("confidence") or 0)))
        missing = valid - seen
        if missing:
            return jsonify(error=f"{len(missing)} student(s) still have no mark. "
                                 "Mark everyone before saving."), 400
        db = dbm.get_db()
        db.execute("DELETE FROM attendance WHERE session_id=?", (session_id,))
        db.executemany("INSERT INTO attendance(session_id,student_id,status,source,confidence) VALUES(?,?,?,?,?)",
                       [(session_id, *c) for c in clean])
        # any change after an upload must be uploaded again, so status goes back to 'verified'
        db.execute("UPDATE sessions SET status='verified', verified_at=(datetime('now','localtime')) WHERE id=?",
                   (session_id,))
        # learn from the faculty's decisions on recognised marks
        for smp in data.get("samples", [])[:200]:
            if smp.get("label") in ("P", "AB") and smp.get("feature"):
                db.execute("INSERT INTO mark_samples(faculty_id,label,feature) VALUES(?,?,?)",
                           (g.user["id"], smp["label"], json.dumps(smp["feature"])))
        db.commit()
        _refit_classifier()
        return jsonify(ok=True, url=url_for("session_view", session_id=session_id))

    @app.route("/sessions/<int:session_id>")
    @login_required
    def session_view(session_id):
        s = own_session(session_id)
        if s["status"] == "draft":
            return redirect(url_for("session_review", session_id=session_id))
        k = own_class(s["class_id"])
        recs = session_records(session_id)
        return render_template("session.html", s=s, k=k, recs=recs,
                               n_p=sum(r["status"] == "P" for r in recs),
                               n_ab=sum(r["status"] == "AB" for r in recs),
                               n_verified=sum(r["source"] != "auto" for r in recs))

    @app.route("/sessions/<int:session_id>/delete", methods=["POST"])
    @login_required
    def session_delete(session_id):
        s = own_session(session_id)
        x("DELETE FROM sessions WHERE id=?", (session_id,))
        flash("Attendance record deleted.", "ok")
        return redirect(url_for("class_view", class_id=s["class_id"]))

    @app.route("/sessions/<int:session_id>/export.<fmt>")
    @login_required
    def session_export(session_id, fmt):
        s = own_session(session_id)
        k = own_class(s["class_id"])
        rows = build_rows(s, k, session_records(session_id), app.config["PORTAL"])
        base = f"Attendance {k['course_code'] or k['name']} {s['date']} P{s['period']}"
        if fmt == "csv":
            return send_file(io.BytesIO(to_csv(rows)), mimetype="text/csv", as_attachment=True,
                             download_name=base + ".csv")
        if fmt == "xlsx":
            return send_file(io.BytesIO(to_xlsx(rows, s["date"])), as_attachment=True,
                             mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                             download_name=base + ".xlsx")
        abort(404)

    @app.route("/sessions/<int:session_id>/upload", methods=["POST"])
    @login_required
    def session_upload(session_id):
        s = own_session(session_id)
        if s["status"] == "draft":
            flash("Verify the attendance before uploading.", "error")
            return redirect(url_for("session_review", session_id=session_id))
        k = own_class(s["class_id"])
        cfg = app.config["PORTAL"]
        payload = build_payload(s, k, session_records(session_id), cfg, g.user)
        try:
            def mock_post(body):
                resp = app.test_client().post("/mock-contineo/api/attendance", json=body)
                return resp.status_code, resp.get_json() or {}
            ref, msg = upload(payload, cfg, mock_post=mock_post)
        except UploadError as e:
            x("UPDATE sessions SET portal_message=? WHERE id=?", (str(e), session_id))
            flash(str(e), "error")
            return redirect(url_for("session_view", session_id=session_id))
        x("""UPDATE sessions SET status='uploaded', portal_ref=?, portal_message=?,
             uploaded_at=(datetime('now','localtime')) WHERE id=?""", (ref, msg, session_id))
        flash(f"Uploaded to {cfg.label}. Reference: {ref or '—'}", "ok")
        return redirect(url_for("session_view", session_id=session_id))

    @app.route("/uploads/<name>")
    @login_required
    def uploaded_image(name):
        own = q("""SELECT 1 FROM sessions s JOIN classes c ON c.id=s.class_id
                   WHERE s.image_path=? AND c.faculty_id=?""", (name, g.user["id"]), one=True)
        if not own:
            abort(404)
        return send_file(Path(app.config["UPLOAD_DIR"]) / name)

    # ---------------- demo Contineo server (CONTINEO_MODE=mock)
    mock_store = Path(app.instance_path) / "mock_contineo.json"

    @app.route("/mock-contineo/api/attendance", methods=["POST"])
    def mock_receive():
        payload = request.get_json(silent=True) or {}
        if not payload.get("attendance"):
            return jsonify(error="attendance list is empty"), 400
        for rec in payload["attendance"]:
            if not rec.get("usn") or rec.get("status") not in ("P", "A", "AB"):
                return jsonify(error=f"bad record {rec}"), 422
        store = json.loads(mock_store.read_text()) if mock_store.exists() else []
        ref = f"CTN-{dt.datetime.now():%Y%m%d}-{len(store) + 1:04d}"
        store.append({"reference": ref, "received_at": dt.datetime.now().isoformat(timespec="seconds"),
                      **payload})
        mock_store.write_text(json.dumps(store, indent=1))
        return jsonify(reference=ref, message=f"{len(payload['attendance'])} records saved on Contineo (demo)")

    @app.route("/mock-contineo")
    def mock_view():
        store = json.loads(mock_store.read_text()) if mock_store.exists() else []
        return render_template("mock_contineo.html", store=list(reversed(store)))

    @app.errorhandler(413)
    def too_big(_e):
        return jsonify(error="Photo is too large (max 25 MB)."), 413
